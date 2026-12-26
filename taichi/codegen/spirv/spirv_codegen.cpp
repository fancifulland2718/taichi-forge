#include "taichi/codegen/spirv/spirv_codegen.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <variant>
#include <future>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>

#include "taichi/analysis/host_range_bounds.h"
#include "taichi/analysis/ndarray_descriptor_origin.h"
#include "taichi/codegen/codegen_utils.h"
#include "taichi/analysis/range_for_bounds.h"
#include "taichi/analysis/range_dispatch.h"
#include "taichi/program/program.h"
#include "taichi/program/kernel.h"
#include "taichi/program/function.h"
#include "taichi/system/profiler.h"
#include "taichi/program/extension.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/visitors.h"
#include "taichi/ir/ir.h"
#include "taichi/ir/analysis.h"
#include "taichi/util/line_appender.h"
#include "taichi/codegen/spirv/kernel_utils.h"
#include "taichi/codegen/spirv/spirv_ir_builder.h"
#include "taichi/codegen/spirv/spirv_f64_math.h"
#include "taichi/codegen/spirv/sparse_grid_layout.h"
#include "taichi/codegen/spirv/spirv_redundancy_elimination.h"
#include "taichi/ir/transforms.h"
#include "taichi/math/arithmetic.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>
#include "fp16.h"

namespace taichi::lang {
namespace spirv {
namespace {

constexpr char kRootBufferName[] = "root_buffer";
constexpr char kGlobalTmpsBufferName[] = "global_tmps_buffer";
constexpr char kArgsBufferName[] = "args_buffer";
constexpr char kRetBufferName[] = "ret_buffer";
constexpr char kListgenBufferName[] = "listgen_buffer";
constexpr char kExtArrBufferName[] = "ext_arr_buffer";
constexpr char kArgPackBufferName[] = "argpack_buffer";
constexpr char kHashOverflowBufferName[] = "hash_overflow_buffer";

constexpr int kMaxNumThreadsGridStrideLoop = 65536 * 2;

// Aim for eight visits per lane while retaining enough parallel work for
// the device. Keep the established grid for large inputs and portable AOT.
constexpr int integer_reduction_grid(int64_t count,
                                     uint32_t block,
                                     uint32_t units,
                                     uint32_t subgroup) {
  constexpr int64_t cap = kMaxNumThreadsGridStrideLoop;
  if (!units || !subgroup || subgroup > 128 || (subgroup & (subgroup - 1)) ||
      !block || block > 1024 || block % subgroup != 0 || count >= 8 * cap)
    return cap;
  const int64_t parallelism = std::max<int64_t>(cap / 4, 16LL * units * subgroup);
  const int64_t threads = std::max(parallelism, (count + 7) / 8);
  return static_cast<int>(std::min(cap, (threads + block - 1) / block * block));
}

static_assert(integer_reduction_grid(400000, 128, 0, 32) == 131072);
static_assert(integer_reduction_grid(400000, 128, 32, 32) == 50048);
static_assert(integer_reduction_grid(400000, 128, 96, 64) == 98304);
static_assert(integer_reduction_grid(2000000, 128, 32, 32) == 131072);

constexpr size_t kHashNoOffset = static_cast<size_t>(-1);

using BufferType = TaskAttributes::BufferType;
using BufferInfo = TaskAttributes::BufferInfo;
using BufferBind = TaskAttributes::BufferBind;
using BufferInfoHasher = TaskAttributes::BufferInfoHasher;

using TextureBind = TaskAttributes::TextureBind;
using AccelerationStructureBind =
    TaskAttributes::AccelerationStructureBind;

struct SpvStatsState {
  std::mutex stats_mutex;
  std::vector<SpvStats> last_stats;
  std::mutex output_mutex;
  bool output_warned{false};
};

SpvStatsState &spv_stats_state() {
  // Intentionally leaked: VS-4 diagnostics are optional and process-lifetime
  // state. Avoiding static destruction removes a shutdown-order race between
  // Python module teardown and late codegen/stat-query calls on Windows DLLs.
  static auto *state = new SpvStatsState;
  return *state;
}

struct DiagnosticOpcodeCounts {
  std::size_t ray_query_initialize{0};
  std::size_t ray_query_getter{0};
  std::size_t cooperative_matrix_load{0};
  std::size_t cooperative_matrix_mul_add{0};
  std::size_t cooperative_matrix_store{0};
  std::size_t function_variable{0};
  std::size_t phi{0};
};

bool is_ray_query_getter(spv::Op op) {
  switch (op) {
    case spv::OpRayQueryGetIntersectionTypeKHR:
    case spv::OpRayQueryGetIntersectionTKHR:
    case spv::OpRayQueryGetIntersectionPrimitiveIndexKHR:
    case spv::OpRayQueryGetIntersectionInstanceIdKHR:
    case spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR:
    case spv::OpRayQueryGetIntersectionGeometryIndexKHR:
    case spv::OpRayQueryGetIntersectionBarycentricsKHR:
    case spv::OpRayQueryGetIntersectionFrontFaceKHR:
      return true;
    default:
      return false;
  }
}

DiagnosticOpcodeCounts count_diagnostic_opcodes(
    const std::vector<std::uint32_t> &words) {
  DiagnosticOpcodeCounts counts;
  for (std::size_t offset = 5; offset < words.size();) {
    const std::uint32_t header = words[offset];
    const std::uint32_t word_count = header >> 16;
    if (word_count == 0 || offset + word_count > words.size()) {
      break;
    }
    const auto op = static_cast<spv::Op>(header & 0xffffu);
    counts.ray_query_initialize += op == spv::OpRayQueryInitializeKHR ? 1 : 0;
    counts.ray_query_getter += is_ray_query_getter(op) ? 1 : 0;
    counts.cooperative_matrix_load +=
        op == spv::OpCooperativeMatrixLoadKHR ? 1 : 0;
    counts.cooperative_matrix_mul_add +=
        op == spv::OpCooperativeMatrixMulAddKHR ? 1 : 0;
    counts.cooperative_matrix_store +=
        op == spv::OpCooperativeMatrixStoreKHR ? 1 : 0;
    counts.phi += op == spv::OpPhi ? 1 : 0;
    if (op == spv::OpVariable && word_count >= 4 &&
        words[offset + 3] == spv::StorageClassFunction) {
      counts.function_variable += 1;
    }
    offset += word_count;
  }
  return counts;
}

std::string json_escape(const std::string &src) {
  std::string out;
  out.reserve(src.size() + 8);
  for (unsigned char c : src) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          out += fmt::format("\\u{:04x}", static_cast<int>(c));
        } else {
          out += static_cast<char>(c);
        }
        break;
    }
  }
  return out;
}

std::string spv_stats_task_to_json(const SpvStats &s) {
  return fmt::format(
      "{{\"kernel\":\"{}\",\"task_id\":{},\"task_name\":\"{}\","
      "\"type\":\"{}\",\"snode_id\":{},\"word_before\":{},"
      "\"word_after\":{},\"opt_run\":{},\"opt_ok\":{},"
      "\"ray_query_initialize_before\":{},"
      "\"ray_query_initialize_after\":{},"
      "\"ray_query_getter_before\":{},\"ray_query_getter_after\":{},"
      "\"cooperative_matrix_load_before\":{},"
      "\"cooperative_matrix_load_after\":{},"
      "\"cooperative_matrix_mul_add_before\":{},"
      "\"cooperative_matrix_mul_add_after\":{},"
      "\"cooperative_matrix_store_before\":{},"
      "\"cooperative_matrix_store_after\":{},"
      "\"function_variable_before\":{},\"function_variable_after\":{},"
      "\"phi_before\":{},\"phi_after\":{},"
      "\"duration_us\":{:.3f},\"is_listgen\":{},\"is_pointer\":{},"
      "\"skipped_passes\":\"{}\"}}",
      json_escape(s.kernel_name), s.task_id, json_escape(s.task_name),
      json_escape(s.task_type), s.snode_id, s.before_words, s.after_words,
      s.opt_run ? "true" : "false", s.opt_ok ? "true" : "false",
      s.ray_query_initialize_before, s.ray_query_initialize_after,
      s.ray_query_getter_before, s.ray_query_getter_after,
      s.cooperative_matrix_load_before, s.cooperative_matrix_load_after,
      s.cooperative_matrix_mul_add_before,
      s.cooperative_matrix_mul_add_after, s.cooperative_matrix_store_before,
      s.cooperative_matrix_store_after,
      s.function_variable_before, s.function_variable_after, s.phi_before,
      s.phi_after, s.opt_us,
      s.listgen_related ? "true" : "false",
      s.pointer_related ? "true" : "false", json_escape(s.skipped_passes));
}

std::string spv_stats_kernel_to_json(const std::string &kernel_name,
                                     const std::vector<SpvStats> &stats) {
  std::vector<std::string> tasks;
  tasks.reserve(stats.size());
  for (const auto &s : stats) {
    tasks.push_back(spv_stats_task_to_json(s));
  }
  return fmt::format("{{\"kernel\":\"{}\",\"tasks\":[{}]}}",
                     json_escape(kernel_name), fmt::join(tasks, ","));
}

void publish_last_spv_stats(const std::vector<SpvStats> &stats) {
  auto &state = spv_stats_state();
  std::lock_guard<std::mutex> guard(state.stats_mutex);
  state.last_stats = stats;
}

bool spv_stats_filter_accepts(const std::string &filter,
                              const SpvStats &stats) {
  if (filter == "all") {
    return true;
  }
  if (filter == "pointer") {
    return stats.pointer_related;
  }
  if (filter == "listgen") {
    return stats.listgen_related;
  }
  return stats.sparse_related;
}

void append_spv_stats_json_line(const std::string &kernel_name,
                                const std::vector<SpvStats> &stats) {
  const char *output_path = std::getenv("TI_VULKAN_SPV_STATS_OUTPUT");
  if (output_path == nullptr || output_path[0] == '\0') {
    return;
  }

  auto &state = spv_stats_state();
  std::lock_guard<std::mutex> guard(state.output_mutex);
  std::ofstream out(output_path, std::ios::out | std::ios::app);
  if (!out) {
    if (!state.output_warned) {
      TI_WARN("Failed to open TI_VULKAN_SPV_STATS_OUTPUT='{}' for append",
              output_path);
      state.output_warned = true;
    }
    return;
  }
  out << spv_stats_kernel_to_json(kernel_name, stats) << '\n';
  out.flush();
  if (!out && !state.output_warned) {
    TI_WARN("Failed to write TI_VULKAN_SPV_STATS_OUTPUT='{}'", output_path);
    state.output_warned = true;
  }
}

void log_spv_stats_to_stderr(const std::string &kernel_name,
                             const std::vector<SpvStats> &stats) {
  size_t total_before = 0;
  size_t total_after = 0;
  int optimizer_skipped = 0;
  int optimizer_failed = 0;
  int listgen_tasks = 0;
  int pointer_tasks = 0;
  for (const auto &s : stats) {
    total_before += s.before_words;
    total_after += s.after_words;
    optimizer_skipped += s.opt_run ? 0 : 1;
    optimizer_failed += s.opt_ok ? 0 : 1;
    listgen_tasks += s.listgen_related ? 1 : 0;
    pointer_tasks += s.pointer_related ? 1 : 0;
    TI_INFO(
        "[VS-4][SPV_STATS] kernel={} task={} type={} snode={} listgen={} "
        "pointer={} opt_run={} opt_ok={} words={}=>{} opt_us={:.3f} "
        "skipped_passes={}",
        kernel_name, s.task_id, s.task_type, s.snode_id, s.listgen_related,
        s.pointer_related, s.opt_run, s.opt_ok, s.before_words, s.after_words,
        s.opt_us, s.skipped_passes);
  }
  TI_INFO(
      "[VS-4][SPV_STATS] kernel={} summary tasks={} listgen_tasks={} "
      "pointer_tasks={} opt_skipped={} opt_failed={} words={}=>{}",
      kernel_name, stats.size(), listgen_tasks, pointer_tasks,
      optimizer_skipped, optimizer_failed, total_before, total_after);
}

std::string buffer_instance_name(BufferInfo b) {
  // https://www.khronos.org/opengl/wiki/Interface_Block_(GLSL)#Syntax
  switch (b.type) {
    case BufferType::Root:
      return std::string(kRootBufferName) + "_" +
             fmt::format("{}", fmt::join(b.root_id, "_"));
    case BufferType::GlobalTmps:
      return kGlobalTmpsBufferName;
    case BufferType::Args:
      return kArgsBufferName;
    case BufferType::Rets:
      return kRetBufferName;
    case BufferType::ListGen:
      return kListgenBufferName;
    case BufferType::ExtArr:
      return std::string(kExtArrBufferName) + "_" +
             fmt::format("{}", fmt::join(b.root_id, "_"));
    case BufferType::ArgPack:
      return std::string(kArgPackBufferName) + "_" +
             fmt::format("{}", fmt::join(b.root_id, "_"));
    case BufferType::NodeAllocatorPool:
      // B-3.a: stable name; the actual binding is unused until B-3.b.
      return std::string("node_pool_") +
             fmt::format("{}", fmt::join(b.root_id, "_"));
    case BufferType::HashOverflow:
      return kHashOverflowBufferName;
    default:
      TI_NOT_IMPLEMENTED;
      break;
  }
  return {};
}

// Classify the immutable lowered body before assigning shader-local IDs.
// Descriptor variants of a function and separate offloads use the same plan.
struct ShaderBodyPlan : BasicStmtVisitor {
  std::vector<FuncCallStmt *> calls;
  std::vector<Stmt *> scalar_slots;

  explicit ShaderBodyPlan(IRNode *root) {
    invoke_default_visitor = true;
    root->accept(this);
    for (const auto &[slot, uses] : slot_uses_) {
      if (uses.stores_in_declaration || uses.starts_with_local_store)
        scalar_slots.push_back(slot);
    }
    decltype(slot_uses_){}.swap(slot_uses_);
  }
  using BasicStmtVisitor::visit;
  void preprocess_container_stmt(Stmt *stmt) override {
    visit(stmt);
  }
  void visit(Stmt *stmt) override {
    if (auto *call = stmt->cast<FuncCallStmt>())
      calls.push_back(call);
    if (auto *slot = stmt->cast<AllocaStmt>(); slot && !slot->is_shared &&
        slot->ret_type.ptr_removed()->is<PrimitiveType>())
      slot_uses_.try_emplace(slot);
    for (int i = 0; i < stmt->num_operands(); ++i) {
      auto *operand = stmt->operand(i);
      if (!operand || !operand->is<AllocaStmt>())
        continue;
      auto found = slot_uses_.find(operand);
      if (found == slot_uses_.end())
        continue;
      const auto type = operand->ret_type.ptr_removed();
      const bool load = stmt->is<LocalLoadStmt>() && stmt->ret_type == type;
      const auto *store = stmt->cast<LocalStoreStmt>();
      if (!load && !(store && store->dest == operand && store->val->ret_type == type)) {
        slot_uses_.erase(found);
        continue;
      }
      auto &uses = found->second;
      if (store && stmt->parent != operand->parent)
        uses.stores_in_declaration = false;
      // A slot declared outside a branch or loop can still be local to its
      // body. An unconditional first store kills the value from any previous
      // iteration. A read before that store or a use outside needs storage.
      if (!uses.first_access) {
        uses.first_access = stmt->parent;
        uses.starts_with_local_store = store != nullptr;
      } else if (uses.first_access != stmt->parent) {
        uses.starts_with_local_store = false;
      }
    }
  }

 private:
  struct SlotUses {
    Block *first_access{nullptr};
    bool stores_in_declaration{true};
    bool starts_with_local_store{false};
  };
  std::unordered_map<Stmt *, SlotUses> slot_uses_;
};

using ShaderBodyPlans = std::unordered_map<IRNode *, ShaderBodyPlan>;

void collect_shader_body_plans(IRNode *root, ShaderBodyPlans &plans) {
  auto [it, inserted] = plans.try_emplace(root, root);
  if (inserted) {
    for (auto *call : it->second.calls)
      collect_shader_body_plans(call->func->ir.get(), plans);
  }
}

class TaskCodegen : public IRVisitor {
 public:
  struct Params {
    const std::vector<CompiledSNodeStructs> &compiled_structs;
    const std::unordered_map<int, int> &snode_to_root;
    const ShaderBodyPlans &body_plans;
    OffloadedStmt *task_ir;
    Arch arch;
    DeviceCapabilityConfig *caps;
    const KernelContextAttributes *ctx_attribs;
    std::string ti_kernel_name;
    int task_id_in_kernel;
    // G11-A (2026-05): bitmasked deactivate 清 data slot 开关。
    bool bitmasked_clear_data_on_deactivate{false};
    // §16.12 (S2): subgroup-ballot 聚合 listgen atomic。
    bool listgen_subgroup_ballot{false};
    // VS-3: emit sparse-list metadata for GfxRuntime host-side reuse.
    bool listgen_reuse{false};
    bool omit_value_names{false};
    bool cas32_add_zero{false};
    bool preserve_float_roundtrips{false};
    uint32_t vulkan_stack_limit{0};
    uint32_t compute_units{0};
    uint32_t subgroup_size{0};
  };

  const bool use_64bit_pointers = false;

  explicit TaskCodegen(const Params &params)
      : arch_(params.arch),
        caps_(params.caps),
        compact_aot_(params.omit_value_names),
        preserve_float_roundtrips_(params.preserve_float_roundtrips),
        vulkan_stack_limit_(params.vulkan_stack_limit),
        compute_units_(params.compute_units),
        subgroup_size_(params.subgroup_size),
        task_ir_(params.task_ir),
        compiled_structs_(params.compiled_structs),
        snode_to_root_(params.snode_to_root),
        body_plans_(params.body_plans),
        ctx_attribs_(params.ctx_attribs),
        task_name_(fmt::format("{}_t{:02d}",
                               params.ti_kernel_name,
                               params.task_id_in_kernel)),
        bitmasked_clear_data_on_deactivate_(
            params.bitmasked_clear_data_on_deactivate),
        listgen_subgroup_ballot_(params.listgen_subgroup_ballot),
        listgen_reuse_(params.listgen_reuse) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;

    ir_ = std::make_shared<spirv::IRBuilder>(
        arch_, caps_, params.omit_value_names, params.cas32_add_zero);
  }

  // Replace the wild '%' in the format string with "%%".
  std::string sanitize_format_string(std::string const &str) {
    std::string sanitized_str;
    for (char c : str) {
      if (c == '%') {
        sanitized_str += "%%";
      } else {
        sanitized_str += c;
      }
    }
    return sanitized_str;
  }

  struct Result {
    std::vector<uint32_t> spirv_code;
    bool has_function_units{false};
    TaskAttributes task_attribs;
    std::unordered_map<std::vector<int>,
                       irpass::ExternalPtrAccess,
                       hashing::Hasher<std::vector<int>>>
        arr_access;
    std::unordered_map<std::vector<int>,
                       irpass::ExternalPtrAccess,
                       hashing::Hasher<std::vector<int>>>
        grad_arr_access;
  };

  Result run() {
    ir_->init_header();
    // Helper workgroup allocations are part of the calling task too.
    task_attribs_.static_shared_array_bytes = task_ir_->bls_size;
    collect_texture_uses(collect_resource_usage(task_ir_));
    for (const auto &path : filtered_textures_)
      TI_ERROR_IF(comparison_textures_.count(path),
                  "A comparison texture cannot also use ordinary filtered sampling; use fetch for raw depth");
    emit_function_units(task_ir_);
    kernel_function_ = ir_->new_function();  // void main();
    ir_->debug_name(spv::OpName, kernel_function_, "main");
    task_attribs_.requested_grid_dim = task_ir_->grid_dim;
    task_attribs_.requested_block_dim = task_ir_->block_dim;
    task_attribs_.source_block_dim_explicit =
        task_ir_->source_block_dim_explicit;

    if (task_ir_->task_type == OffloadedTaskType::serial) {
      generate_serial_kernel(task_ir_);
    } else if (task_ir_->task_type == OffloadedTaskType::range_for) {
      // struct_for is automatically lowered to ranged_for for dense snodes
      generate_range_for_kernel(task_ir_);
    } else if (task_ir_->task_type == OffloadedTaskType::struct_for) {
      generate_struct_for_kernel(task_ir_);
    } else if (task_ir_->task_type == OffloadedTaskType::listgen) {
      generate_listgen_kernel(task_ir_);
    } else if (task_ir_->task_type == OffloadedTaskType::gc) {
      // G1.b: pointer-SNode pool recycling is performed inline by the
      // CAS-marker / freelist deactivate path (see pointer_deactivate). The
      // separate gc offload that the LLVM backend uses for compaction has
      // no work to do on SPIR-V, so we emit an empty serial kernel.
      generate_gc_noop_kernel(task_ir_);
    } else {
      TI_ERROR("Unsupported offload type={} on SPIR-V codegen",
               task_ir_->task_name());
    }
    annotate_sparse_list_metadata(task_ir_);
    // Headers need global information, so it has to be delayed after visiting
    // the task IR.
    emit_headers();

    Result res;
    res.spirv_code = ir_->finalize();
    res.has_function_units = !function_units_.empty();
    res.task_attribs = std::move(task_attribs_);
    res.arr_access = irpass::detect_external_ptr_access_in_task(task_ir_);
    res.grad_arr_access =
        irpass::detect_external_ptr_access_in_task(task_ir_, /*is_grad=*/true);
    for (const auto &[resource, buffer] : function_array_buffers_) {
      auto access = buffer_access_map_.find(buffer);
      if (access == buffer_access_map_.end())
        continue;
      auto &table = resource.second ? res.grad_arr_access : res.arr_access;
      auto &flags = table[resource.first];
      flags = flags | static_cast<irpass::ExternalPtrAccess>(access->second);
    }

    return res;
  }

  void visit(OffloadedStmt *) override {
    TI_ERROR("This codegen is supposed to deal with one offloaded task");
  }

  void annotate_sparse_list_metadata(OffloadedStmt *stmt) {
    if (!listgen_reuse_) {
      return;
    }

    TI_ASSERT_INFO(
        !task_attribs_.may_mutate_sparse_topology ||
            task_attribs_.sparse_mutation_snode_id != TaskAttributes::kSparseMutationNone,
        "Sparse topology mutation requires a concrete node or an unknown target");
    if (stmt->task_type == OffloadedTaskType::listgen &&
        stmt->snode != nullptr && stmt->snode->parent != nullptr) {
      task_attribs_.sparse_list_op = TaskAttributes::kSparseListOpListgen;
      task_attribs_.sparse_list_snode_id = stmt->snode->id;
      task_attribs_.sparse_list_parent_snode_id = stmt->snode->parent->id;
    }
  }

  void visit(Block *stmt) override {
    for (auto &s : stmt->statements) {
      // A continue terminates this basic block. Fast compilation can retain
      // unreachable IR after it; emitting those statements would place SPIR-V
      // instructions after OpBranch and before the next OpLabel. Leave the
      // flag set so the enclosing control-flow visitor skips its own branch.
      if (gen_label_) {
        break;
      }
      if (offload_loop_motion_.find(s.get()) == offload_loop_motion_.end()) {
        s->accept(this);
      }
    }
  }

  void visit(PrintStmt *stmt) override {
    if (!caps_->get(DeviceCapability::spirv_has_non_semantic_info)) {
      return;
    }

    std::string formats;
    std::vector<Value> vals;

    for (auto i = 0; i < stmt->contents.size(); ++i) {
      auto const &content = stmt->contents[i];
      auto const &format = stmt->formats[i];
      if (std::holds_alternative<Stmt *>(content)) {
        auto arg_stmt = std::get<Stmt *>(content);
        TI_ASSERT(!arg_stmt->ret_type->is<TensorType>());

        auto value = ir_->query_value(arg_stmt->raw_name());
        vals.push_back(value);

        auto &&merged_format = merge_printf_specifier(
            format, data_type_format(arg_stmt->ret_type));
        // Vulkan doesn't support length, flags, or width specifier, except for
        // unsigned long.
        // https://vulkan.lunarg.com/doc/view/1.3.204.1/windows/debug_printf.html
        auto &&[format_flags, format_width, format_precision, format_length,
                format_conversion] = parse_printf_specifier(merged_format);
        if (!format_flags.empty()) {
          TI_WARN(
              "The printf flags '{}' are not supported in Vulkan, "
              "and will be discarded.",
              format_flags);
          format_flags.clear();
        }
        if (!format_width.empty()) {
          TI_WARN(
              "The printf width modifier '{}' is not supported in Vulkan, "
              "and will be discarded.",
              format_width);
          format_width.clear();
        }
        if (!format_length.empty() &&
            !(format_length == "l" &&
              (format_conversion == "u" || format_conversion == "x"))) {
          TI_WARN(
              "The printf length modifier '{}' is not supported in Vulkan, "
              "and will be discarded.",
              format_length);
          format_length.clear();
        }
        formats +=
            "%" +
            format_precision.append(format_length).append(format_conversion);
      } else {
        auto arg_str = std::get<std::string>(content);
        formats += sanitize_format_string(arg_str);
      }
    }
    ir_->call_debugprintf(formats, vals);
  }

  void visit(ConstStmt *const_stmt) override {
    // Named statements keep their own debug IDs. Compact AOT can share the
    // same typed literal across all its uses within the shader.
    auto get_const = [&](const TypedConstant &const_val) {
      auto dt = const_val.dt.ptr_removed();
      spirv::SType stype = ir_->get_primitive_type(dt);

      if (dt->is_primitive(PrimitiveTypeID::f32)) {
        return ir_->float_immediate_number(
            stype, static_cast<double>(const_val.val_f32), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::f16)) {
        // Ref: See taichi::lang::TypedConstant::TypedConstant()
        // FP16 is stored as FP32 on host side,
        // as some CPUs does not have native FP16 (and no libc support)
        return ir_->float_immediate_number(
            stype, static_cast<double>(const_val.val_f32), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::i32)) {
        return ir_->int_immediate_number(
            stype, static_cast<int64_t>(const_val.val_i32), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::i64)) {
        return ir_->int_immediate_number(
            stype, static_cast<int64_t>(const_val.val_i64), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::f64)) {
        return ir_->float_immediate_number(
            stype, static_cast<double>(const_val.val_f64), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::i8)) {
        return ir_->int_immediate_number(
            stype, static_cast<int64_t>(const_val.val_i8), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::i16)) {
        return ir_->int_immediate_number(
            stype, static_cast<int64_t>(const_val.val_i16), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::u1)) {
        return ir_->uint_immediate_number(
            stype, static_cast<uint64_t>(const_val.val_u1), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::u8)) {
        return ir_->uint_immediate_number(
            stype, static_cast<uint64_t>(const_val.val_u8), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::u16)) {
        return ir_->uint_immediate_number(
            stype, static_cast<uint64_t>(const_val.val_u16), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::u32)) {
        return ir_->uint_immediate_number(
            stype, static_cast<uint64_t>(const_val.val_u32), compact_aot_);
      } else if (dt->is_primitive(PrimitiveTypeID::u64)) {
        return ir_->uint_immediate_number(
            stype, static_cast<uint64_t>(const_val.val_u64), compact_aot_);
      } else {
        TI_P(data_type_name(dt));
        TI_NOT_IMPLEMENTED
        return spirv::Value();
      }
    };

    spirv::Value val = get_const(const_stmt->val);
    ir_->register_value(const_stmt->raw_name(), val);
  }

  void visit(AllocaStmt *alloca) override {
    spirv::Value ptr_val;
    auto alloca_type = alloca->ret_type.ptr_removed();
    if (compact_aot_) {
      if (auto it = local_values_.find(alloca); it != local_values_.end()) {
        it->second = ir_->get_zero(ir_->get_primitive_type(alloca_type));
        return;
      }
    }
    if (auto tensor_type = alloca_type->cast<TensorType>()) {
      auto elem_num = tensor_type->get_num_elements();
      spirv::SType elem_type =
          local_storage_type(alloca, tensor_type->get_element_type());
      // Different continuation cases can lower the same local. Whole-array
      // spills and restores must use the same SPIR-V array type ID.
      spirv::SType arr_type;
      if (tail_loop_ && tail_loop_->stack && !alloca->is_shared) {
        auto [it, first] = tail_loop_->stack->array_types.try_emplace(alloca);
        if (first)
          it->second = ir_->get_array_type(elem_type, elem_num);
        arr_type = it->second;
      } else {
        arr_type = ir_->get_array_type(elem_type, elem_num);
      }
      if (alloca->is_shared) {  // for shared memory / workgroup memory
        constexpr int kSharedArrayAlignment = 8;
        const int shared_array_bytes =
            elem_num * data_type_size(tensor_type->get_element_type());
        task_attribs_.static_shared_array_bytes =
            (task_attribs_.static_shared_array_bytes +
             kSharedArrayAlignment - 1) /
            kSharedArrayAlignment * kSharedArrayAlignment;
        task_attribs_.static_shared_array_bytes += shared_array_bytes;
        ptr_val = ir_->alloca_workgroup_array(arr_type);
        shared_array_binds_.push_back(ptr_val);
      } else {  // for function memory
        ptr_val = ir_->alloca_variable(arr_type);
      }
    } else {
      // Alloca for a single variable
      spirv::SType src_type = ir_->get_primitive_type(alloca_type);
      ptr_val = ir_->alloca_variable(src_type);
      ir_->store_variable(ptr_val, ir_->get_zero(src_type));
    }
    ir_->register_value(alloca->raw_name(), ptr_val);
  }

  // The AD pass scalarizes the entries and sizes the history. Keep it in
  // function storage so each invocation can take a different path.
  struct AdStack {
    spirv::SType type;
    spirv::Value primal, adjoint, top;
  };
  std::unordered_map<Stmt *, AdStack> ad_stacks_;

  void visit(AdStackAllocaStmt *stmt) override {
    TI_ASSERT(stmt->max_size > 0);
    auto type = ir_->get_primitive_type(stmt->ret_type);
    auto array = ir_->get_array_type(type, stmt->max_size);
    auto top = ir_->alloca_variable(ir_->i32_type());
    ir_->store_variable(top, ir_->int_immediate_number(ir_->i32_type(), -1));
    ad_stacks_.emplace(stmt, AdStack{type, ir_->alloca_variable(array),
                                     ir_->alloca_variable(array), top});
  }

  spirv::Value ad_entry(const AdStack &stack, spirv::Value array,
                        spirv::Value index) {
    auto ptr = ir_->get_pointer_type(stack.type, spv::StorageClassFunction);
    return ir_->make_value(spv::OpAccessChain, ptr, array, index);
  }

  spirv::Value ad_top(const AdStack &stack) {
    return ir_->load_variable(stack.top, ir_->i32_type());
  }

  void visit(AdStackPushStmt *stmt) override {
    const auto &stack = ad_stacks_.at(stmt->stack);
    auto index = ir_->add(ad_top(stack),
                          ir_->int_immediate_number(ir_->i32_type(), 1));
    ir_->store_variable(stack.top, index);
    ir_->store_variable(ad_entry(stack, stack.primal, index),
                        ir_->query_value(stmt->v->raw_name()));
    ir_->store_variable(ad_entry(stack, stack.adjoint, index),
                        ir_->get_zero(stack.type));
  }

  void visit(AdStackPopStmt *stmt) override {
    const auto &stack = ad_stacks_.at(stmt->stack);
    auto index = ir_->sub(ad_top(stack),
                          ir_->int_immediate_number(ir_->i32_type(), 1));
    ir_->store_variable(stack.top, index);
  }

  void visit(AdStackLoadTopStmt *stmt) override {
    const auto &stack = ad_stacks_.at(stmt->stack);
    auto ptr = ad_entry(stack, stack.primal, ad_top(stack));
    ir_->register_value(stmt->raw_name(), stmt->return_ptr
                                              ? ptr
                                              : ir_->load_variable(ptr, stack.type));
  }

  void visit(AdStackLoadTopAdjStmt *stmt) override {
    const auto &stack = ad_stacks_.at(stmt->stack);
    auto ptr = ad_entry(stack, stack.adjoint, ad_top(stack));
    ir_->register_value(stmt->raw_name(), ir_->load_variable(ptr, stack.type));
  }

  void visit(AdStackAccAdjointStmt *stmt) override {
    const auto &stack = ad_stacks_.at(stmt->stack);
    auto ptr = ad_entry(stack, stack.adjoint, ad_top(stack));
    auto sum = ir_->add(ir_->load_variable(ptr, stack.type),
                        ir_->query_value(stmt->v->raw_name()));
    ir_->store_variable(ptr, sum);
  }

  void visit(DynamicSharedPtrStmt *stmt) override {
    const auto dt = stmt->ret_type.ptr_removed();
    const auto element = local_storage_type(stmt, dt);
    auto &array = model_shared_variables_[stmt->allocation_id];
    if (!array.id) {
      // SpecId zero is LocalSize.x. The remaining ids name allocations,
      // independently of optimizer renumbering and debug names.
      auto length = ir_->workgroup_spec_constant(1u + stmt->allocation_id);
      array = ir_->alloca_workgroup_array(
          ir_->workgroup_array_type(element, length));
      shared_array_binds_.push_back(array);
      if (current_function_) {
        TI_ERROR_IF(task_ir_->task_type != OffloadedTaskType::range_for,
                    "Model-sized SharedArray requires a parallel kernel range");
        DynamicSharedArray layout;
        layout.allocation_id = stmt->allocation_id;
        layout.element_bytes = data_type_size(dt);
        for (auto *size : stmt->shape) {
          auto bound = describe_host_range_bound(size, current_function_->args_type);
          TI_ERROR_IF(!bound,
                      "SharedArray dimensions must use immutable arguments");
          layout.extents.push_back(std::move(*bound));
        }
        function_layouts_.at(current_function_).shared_arrays.push_back(
            std::move(layout));
      } else {
        task_attribs_.model_shared_arrays.push_back(stmt->layout);
      }
    }
    auto pointer = ir_->get_pointer_type(element, spv::StorageClassWorkgroup);
    ir_->register_value(
        stmt->raw_name(),
        ir_->make_value(spv::OpAccessChain, pointer, array,
                        ir_->query_value(stmt->offset->raw_name())));
  }

  void visit(MatrixPtrStmt *stmt) override {
    spirv::Value ptr_val;
    spirv::Value origin_val = ir_->query_value(stmt->origin->raw_name());
    spirv::Value offset_val = ir_->query_value(stmt->offset->raw_name());
    auto dt = stmt->element_type().ptr_removed();
    if (stmt->offset_used_as_index()) {
      if (stmt->origin->is<AllocaStmt>()) {
        spirv::SType ptr_type = ir_->get_pointer_type(
            local_storage_type(stmt->origin, dt), origin_val.stype.storage_class);
        ptr_val = ir_->make_value(spv::OpAccessChain, ptr_type, origin_val,
                                  offset_val);
        if (stmt->origin->as<AllocaStmt>()->is_shared) {
          ptr_to_buffers_[stmt] = ptr_to_buffers_[stmt->origin];
        }
      } else if (stmt->origin->is<GlobalTemporaryStmt>()) {
        spirv::Value dt_bytes = ir_->int_immediate_number(
            ir_->i32_type(), ir_->get_primitive_type_size(dt), false);
        spirv::Value offset_bytes = ir_->mul(dt_bytes, offset_val);
        ptr_val = ir_->add(origin_val, offset_bytes);
        ptr_to_buffers_[stmt] = ptr_to_buffers_[stmt->origin];
      } else {
        TI_NOT_IMPLEMENTED;
      }
    } else {  // offset used as bytes
      ptr_val = ir_->add(origin_val, ir_->cast(origin_val.stype, offset_val));
      ptr_to_buffers_[stmt] = ptr_to_buffers_[stmt->origin];
    }
    // C-2.5: forward chunk_idx if origin had one (chunked pool routing).
    {
      auto it = ptr_to_chunk_idx_.find(stmt->origin);
      if (it != ptr_to_chunk_idx_.end()) {
        ptr_to_chunk_idx_[stmt] = it->second;
      }
    }
    ir_->register_value(stmt->raw_name(), ptr_val);
  }

  void visit(LocalLoadStmt *stmt) override {
    auto ptr = stmt->src;
    if (compact_aot_) {
      if (auto it = local_values_.find(ptr); it != local_values_.end()) {
        ir_->register_value(stmt->raw_name(), it->second);
        return;
      }
    }
    spirv::Value ptr_val = ir_->query_value(ptr->raw_name());
    const auto value_type = ir_->get_primitive_type(stmt->element_type());
    spirv::Value val =
        ir_->load_variable(ptr_val, local_storage_type(ptr, stmt->element_type()));
    if (val.stype.id != value_type.id) {
      val = ir_->make_value(spv::OpBitcast, value_type, val);
    }
    ir_->register_value(stmt->raw_name(), val);
  }

  void visit(LocalStoreStmt *stmt) override {
    if (compact_aot_) {
      if (auto it = local_values_.find(stmt->dest); it != local_values_.end()) {
        it->second = ir_->query_value(stmt->val->raw_name());
        return;
      }
    }
    spirv::Value ptr_val = ir_->query_value(stmt->dest->raw_name());
    spirv::Value val = ir_->query_value(stmt->val->raw_name());
    if (uses_shared_cas_storage(stmt->dest)) {
      val = ir_->make_value(spv::OpBitcast,
                            ir_->get_primitive_uint_type(stmt->val->ret_type), val);
    }
    ir_->store_variable(ptr_val, val);
  }

  void visit(GetRootStmt *stmt) override {
    const int root_id = snode_to_root_.at(stmt->root()->id);
    root_stmts_[root_id] = stmt;
    // get_buffer_value({BufferType::Root, root_id}, PrimitiveType::u32);
    spirv::Value root_val = make_pointer(0);
    ir_->register_value(stmt->raw_name(), root_val);
  }

  void visit(ClearListStmt *stmt) override {
    // No-op on SPIR-V/GFX backend. The runtime fills the listgen buffer with
    // zeros at dispatch time of the corresponding listgen task
    // (see taichi/runtime/gfx/runtime.cpp `if (attribs.task_type ==
    // OffloadedTaskType::listgen) { ... buffer_fill(0) ... }`). The
    // ClearListStmt thus appears in a serial offload that emits an empty
    // kernel here.
    (void)stmt;
  }

  void visit(GetChStmt *stmt) override {
    // TODO: GetChStmt -> GetComponentStmt ?
    const int root = snode_to_root_.at(stmt->input_snode->id);

    const auto &snode_descs = compiled_structs_[root].snode_descriptors;
    auto *out_snode = stmt->output_snode;
    TI_ASSERT(snode_descs.at(stmt->input_snode->id).get_child(stmt->chid) ==
              out_snode);

    const auto &desc = snode_descs.at(out_snode->id);

    spirv::Value input_ptr_val = ir_->query_value(stmt->input_ptr->raw_name());

    // G9.2 (2026-04-30): quant_array forwards both the byte address and
    // the bit offset of its parent unchanged -- the only "child" of a
    // quant_array is the quant `place`, which logically lives at the
    // same packed bit position computed by SNodeLookupStmt above.
    // Mirrors codegen_llvm.cpp::TaskCodeGenLLVM::visit(GetChStmt) for
    // SNodeType::quant_array.
    if (stmt->input_snode->type == SNodeType::quant_array) {
      ir_->register_value(stmt->raw_name(), input_ptr_val);
      auto it = bit_ptr_bit_offsets_.find(stmt->input_ptr);
      if (it != bit_ptr_bit_offsets_.end()) {
        bit_ptr_bit_offsets_[stmt] = it->second;
      }
      // C-2.5: forward chunk_idx through quant_array (byte addr unchanged).
      {
        auto cit = ptr_to_chunk_idx_.find(stmt->input_ptr);
        if (cit != ptr_to_chunk_idx_.end()) {
          ptr_to_chunk_idx_[stmt] = cit->second;
        }
      }
      if (out_snode->is_place()) {
        TI_ASSERT(ptr_to_buffers_.count(stmt) == 0);
        // B-3.c-2: leaves under a pointer ancestor live in that pointer's
        // independent pool buffer (when independent_pool=ON); otherwise
        // root_buffer (OFF default, byte-equal).
        ptr_to_buffers_[stmt] = container_buffer_info(out_snode, root);
      }
      return;
    }

    // G9.3b (2026-05-01): GetChStmt(bit_struct -> place) produces a
    // bit-pointer whose bit offset is the constant
    // BitStructType::get_member_bit_offset(child_id_in_bit_struct).
    // The byte address (parent's physical word) is forwarded
    // unchanged.  Mirrors codegen_llvm.cpp::TaskCodeGenLLVM::visit
    // (GetChStmt) for the is_bit_pointer branch.
    if (stmt->input_snode->type == SNodeType::bit_struct) {
      ir_->register_value(stmt->raw_name(), input_ptr_val);
      auto *bst = stmt->input_snode->dt->as<BitStructType>();
      const int member_bit_off =
          bst->get_member_bit_offset(out_snode->id_in_bit_struct);
      DataType phys = bst->get_physical_type();
      SType phys_uint_stype =
          ir_->get_primitive_type(ir_->get_taichi_uint_type(phys));
      bit_ptr_bit_offsets_[stmt] = ir_->uint_immediate_number(
          phys_uint_stype, static_cast<uint64_t>(member_bit_off));
      // C-2.5: forward chunk_idx through bit_struct (byte addr unchanged).
      {
        auto cit = ptr_to_chunk_idx_.find(stmt->input_ptr);
        if (cit != ptr_to_chunk_idx_.end()) {
          ptr_to_chunk_idx_[stmt] = cit->second;
        }
      }
      if (out_snode->is_place()) {
        TI_ASSERT(ptr_to_buffers_.count(stmt) == 0);
        // B-3.c-2: see container_buffer_info note above.
        ptr_to_buffers_[stmt] = container_buffer_info(out_snode, root);
      }
      return;
    }

    spirv::Value offset = make_pointer(desc.mem_offset_in_parent_cell);
    spirv::Value val = ir_->add(input_ptr_val, offset);
    ir_->register_value(stmt->raw_name(), val);

    // C-2.5: forward chunk_idx through plain GetCh (byte addr advances
    // within the same cell, which lives in the same chunk).
    {
      auto cit = ptr_to_chunk_idx_.find(stmt->input_ptr);
      if (cit != ptr_to_chunk_idx_.end()) {
        ptr_to_chunk_idx_[stmt] = cit->second;
      }
    }

    if (out_snode->is_place()) {
      TI_ASSERT(ptr_to_buffers_.count(stmt) == 0);
      // B-3.c-2: see container_buffer_info note above.
      ptr_to_buffers_[stmt] = container_buffer_info(out_snode, root);
    }
    // G9.3b: BitStructStoreStmt's `ptr` is a GetChStmt(dense -> bit_struct)
    // (or its forwarding SNodeLookupStmt). The bit_struct itself is not a
    // place, so we must explicitly register the buffer mapping so that
    // at_buffer() can locate the root buffer in the BitStructStoreStmt
    // visitor.
    if (out_snode->type == SNodeType::bit_struct) {
      // B-3.c-2: bit_struct under a pointer ancestor uses that pool buffer.
      ptr_to_buffers_[stmt] = container_buffer_info(out_snode, root);
    }
  }

  enum class ActivationOp { activate, deactivate, query };

  // B-3.c-2（2026-05）：返回一个 byte_offset 用于寻址 `sn` 容器（slot 表 /
  // bitmask 字 / dynamic length / cell 数据）时所在的 buffer。当 sn 有最近
  // pointer 祖先且该祖先 pool_buffer_binding_id>=0 时，sn 的容器位于该
  // pointer 的独立 NodeAllocatorPool buffer；否则位于 root buffer。OFF
  // 默认所有 pointer.binding_id==-1，结果总是 (Root, root_id)，行为字节
  // 等价旧路径。
  BufferInfo container_buffer_info(const SNode *sn, int root_id) {
    for (auto *p = sn ? sn->parent : nullptr; p != nullptr; p = p->parent) {
      if (p->type == SNodeType::pointer) {
        const auto &cs = compiled_structs_[root_id];
        auto it = cs.pointer_contracts.find(p->id);
        if (it != cs.pointer_contracts.end() &&
            it->second.pool_buffer_binding_id >= 0) {
          return BufferInfo(BufferType::NodeAllocatorPool,
                            it->second.pool_buffer_binding_id);
        }
      }
    }
    return BufferInfo(BufferType::Root, root_id);
  }

  spirv::Value container_buffer_value(const SNode *sn, int root_id) {
    return get_buffer_value(container_buffer_info(sn, root_id),
                            PrimitiveType::u32);
  }

  // C-2.5 (2026-05): if a NodeAllocatorPool binding `binding_id` belongs to
  // a chunked allocator, return its contract; else nullptr. Used by
  // get_buffer_value to emit a descriptor array variable
  // (buffer_array_argument) instead of a single-buffer variable.
  //
  // 2026-05-02 fix: pointer_contracts is keyed by SNode id, not by binding
  // id. The previous implementation used `find(binding_id)` which only
  // happened to work because pool_buffer_binding_id == snode_id by
  // construction; iterate on values and match on `pool_buffer_binding_id`
  // to keep the lookup well-defined.
  // 2026-05-02 §13.4: drop the `max_chunks > 1u` precondition. The
  // SNodeLookupStmt visitor records `ptr_to_chunk_idx_` for *any* chunked
  // allocator (including max_chunks==1, where chunk_idx is structurally
  // 0); at_buffer then asserts `kChunkedArrayPtr` on the resolved buffer.
  // Emit a descriptor array (length 1) so the buffer flag matches. This
  // costs one extra OpAccessChain step at run time but keeps the codegen
  // invariant uniform.
  // C-2.5 §13.4 (2026-05-02): chunked allocator now flattens to a single
  // contiguous pool buffer (see snode_struct_compiler.cpp pool_cells = capacity
  // for AllocatorKind::Chunked). The descriptor-array path was unsound on
  // drivers without `SPV_EXT_descriptor_indexing`/`NonUniform` decoration
  // (collapsed all accesses to chunk[0]). Returning nullptr unconditionally
  // routes NodeAllocatorPool through the standard single-buffer codegen
  // (kStructArrayPtr), byte-equivalent to AllocatorKind::Bump.
  const SpirvAllocatorContract *lookup_chunked_pool_contract(int binding_id) {
    (void)binding_id;
    return nullptr;
  }

  bool supports_dense_place(DataType dt) const {
    if (dt == PrimitiveType::f32 || dt == PrimitiveType::i32 ||
        dt == PrimitiveType::u32)
      return true;
    // SNode layout aligns ordinary scalar places to their storage width.
    // Packed values and boolean conversions do not have this property.
    return arch_ == Arch::vulkan &&
           (dt == PrimitiveType::i8 || dt == PrimitiveType::u8 ||
            dt == PrimitiveType::i16 || dt == PrimitiveType::u16 ||
            dt == PrimitiveType::f16 || dt == PrimitiveType::i64 ||
            dt == PrimitiveType::u64 || dt == PrimitiveType::f64);
  }

  static constexpr uint32_t kNativeAtomic = 1u << 2;

  static bool needs_coherence(uint32_t effects) {
    return effects != BufferBind::kAccessRead &&
           effects != BufferBind::kAccessWrite && effects != kNativeAtomic;
  }

  const SNode *mark_buffer_access(const BufferInfo &buffer,
                                  uint32_t access,
                                  const GetChStmt *direct = nullptr,
                                  bool native_atomic = false) {
    // Keep the whole-buffer effects for dispatch barriers and bindings.
    buffer_access_map_[buffer] |= access;
    if (buffer.type != BufferType::Root)
      return nullptr;

    // Distinct dense scalar places occupy disjoint storage, even in one
    // interleaved cell. Union effects across the whole task (including loop
    // backedges), even after discovering an overlap on a different place.
    // Native atomics carry their own visibility scope. Only an exclusively
    // atomic place can rely on it. CAS loops may contain ordinary loads.
    const auto *leaf = direct ? direct->output_snode : nullptr;
    if (leaf && leaf->is_place() && leaf->is_path_all_dense &&
        !leaf->is_bit_level && !direct->is_bit_vectorized &&
        direct->ret_type.ptr_removed() == leaf->dt &&
        supports_dense_place(leaf->dt)) {
      auto &effects = dense_place_access_[leaf->id];
      effects |= native_atomic ? kNativeAtomic : access;
      if (needs_coherence(effects))
        coherent_roots_.insert(buffer);
      return leaf;
    }
    coherent_roots_.insert(buffer);
    unknown_access_roots_.insert(buffer);
    return nullptr;
  }

  const SNode *mark_pointer_access(const Stmt *ptr,
                                   uint32_t access,
                                   bool scalar_access = false,
                                   bool native_atomic = false) {
    auto it = ptr_to_buffers_.find(ptr);
    if (it != ptr_to_buffers_.end()) {
      return mark_buffer_access(it->second, access,
                                scalar_access ? ptr->cast<GetChStmt>() : nullptr,
                                native_atomic);
    }
    return nullptr;
  }

  spirv::Value bitmasked_activation(ActivationOp op,
                                    spirv::Value parent_ptr,
                                    int root_id,
                                    const SNode *sn,
                                    spirv::Value input_index) {
    mark_buffer_access(container_buffer_info(sn, root_id),
                       op == ActivationOp::query
                           ? BufferBind::kAccessRead
                           : BufferBind::kAccessReadWrite);
    spirv::SType ptr_dt = parent_ptr.stype;
    const auto &snode_descs = compiled_structs_[root_id].snode_descriptors;
    const auto &desc = snode_descs.at(sn->id);

    auto bitmask_word_index =
        ir_->make_value(spv::OpShiftRightLogical, ptr_dt, input_index,
                        ir_->uint_immediate_number(ptr_dt, 5));
    auto bitmask_bit_index =
        ir_->make_value(spv::OpBitwiseAnd, ptr_dt, input_index,
                        ir_->uint_immediate_number(ptr_dt, 31));
    auto bitmask_mask = ir_->make_value(spv::OpShiftLeftLogical, ptr_dt,
                                        ir_->const_i32_one_, bitmask_bit_index);

    // B-3.c-2: bitmasked container lives in the parent's container buffer
    // (root_buffer when no pointer ancestor; pointer ancestor's pool buffer
    // otherwise). OFF default has no pointer.binding_id>=0 → root buffer.
    auto buffer = container_buffer_value(sn, root_id);
    auto bitmask_word_ptr =
        ir_->make_value(spv::OpShiftLeftLogical, ptr_dt, bitmask_word_index,
                        ir_->uint_immediate_number(ir_->u32_type(), 2));
    bitmask_word_ptr = ir_->add(bitmask_word_ptr, mask_offset(desc));
    bitmask_word_ptr = ir_->add(parent_ptr, bitmask_word_ptr);
    bitmask_word_ptr = ir_->make_value(
        spv::OpShiftRightLogical, ir_->u32_type(), bitmask_word_ptr,
        ir_->uint_immediate_number(ir_->u32_type(), 2));
    bitmask_word_ptr =
        ir_->struct_array_access(ir_->u32_type(), buffer, bitmask_word_ptr);

    if (op == ActivationOp::activate) {
      return ir_->make_value(spv::OpAtomicOr, ir_->u32_type(), bitmask_word_ptr,
                             /*scope=*/ir_->const_i32_one_,
                             /*semantics=*/ir_->const_i32_zero_, bitmask_mask);
    } else if (op == ActivationOp::deactivate) {
      bitmask_mask = ir_->make_value(spv::OpNot, ir_->u32_type(), bitmask_mask);
      return ir_->make_value(spv::OpAtomicAnd, ir_->u32_type(),
                             bitmask_word_ptr,
                             /*scope=*/ir_->const_i32_one_,
                             /*semantics=*/ir_->const_i32_zero_, bitmask_mask);
    } else {
      auto bitmask_val = ir_->load_variable(bitmask_word_ptr, ir_->u32_type());
      auto bit = ir_->make_value(spv::OpShiftRightLogical, ir_->u32_type(),
                                 bitmask_val, bitmask_bit_index);
      bit = ir_->make_value(spv::OpBitwiseAnd, ir_->u32_type(), bit,
                            ir_->uint_immediate_number(ir_->u32_type(), 1));
      return ir_->make_value(spv::OpUGreaterThan, ir_->bool_type(), bit,
                             ir_->uint_immediate_number(ir_->u32_type(), 0));
    }
  }

  spirv::Value hash_mix_u32(spirv::Value x) {
    auto u32_t = ir_->u32_type();
    x = ir_->make_value(spv::OpBitwiseXor, u32_t, x,
                        ir_->make_value(spv::OpShiftRightLogical, u32_t, x,
                                        ir_->uint_immediate_number(u32_t, 16)));
    x = ir_->mul(x, ir_->uint_immediate_number(u32_t, 0x7feb352du));
    x = ir_->make_value(spv::OpBitwiseXor, u32_t, x,
                        ir_->make_value(spv::OpShiftRightLogical, u32_t, x,
                                        ir_->uint_immediate_number(u32_t, 15)));
    x = ir_->mul(x, ir_->uint_immediate_number(u32_t, 0x846ca68bu));
    x = ir_->make_value(spv::OpBitwiseXor, u32_t, x,
                        ir_->make_value(spv::OpShiftRightLogical, u32_t, x,
                                        ir_->uint_immediate_number(u32_t, 16)));
    return x;
  }

  spirv::Value hash_u32_ptr(spirv::Value buffer,
                            spirv::Value base_byte_offset,
                            size_t member_offset,
                            spirv::Value index_u32) {
    auto u32_t = ir_->u32_type();
    auto byte_offset = ir_->add(
        base_byte_offset,
        ir_->uint_immediate_number(u32_t, static_cast<uint32_t>(member_offset)));
    auto elem_byte_offset = ir_->make_value(
        spv::OpShiftLeftLogical, u32_t, index_u32,
        ir_->uint_immediate_number(u32_t, 2));
    byte_offset = ir_->add(byte_offset, elem_byte_offset);
    auto word_idx = ir_->make_value(spv::OpShiftRightLogical, u32_t,
                                    byte_offset,
                                    ir_->uint_immediate_number(u32_t, 2));
    return ir_->struct_array_access(u32_t, buffer, word_idx);
  }

  spirv::Value hash_state_ptr(spirv::Value buffer,
                              spirv::Value base_byte_offset,
                              const SNodeDescriptor &desc,
                              spirv::Value bucket_u32) {
    return hash_u32_ptr(buffer, base_byte_offset, desc.hash_state_offset,
                        bucket_u32);
  }

  spirv::Value hash_key_ptr(spirv::Value buffer,
                            spirv::Value base_byte_offset,
                            const SNodeDescriptor &desc,
                            spirv::Value bucket_u32) {
    return hash_u32_ptr(buffer, base_byte_offset, desc.hash_key_offset,
                        bucket_u32);
  }

  spirv::Value hash_counter_ptr(spirv::Value buffer,
                                spirv::Value base_byte_offset,
                                size_t member_offset) {
    auto u32_t = ir_->u32_type();
    auto byte_offset = ir_->add(
        base_byte_offset,
        ir_->uint_immediate_number(u32_t, static_cast<uint32_t>(member_offset)));
    auto word_idx = ir_->make_value(spv::OpShiftRightLogical, u32_t,
                                    byte_offset,
                                    ir_->uint_immediate_number(u32_t, 2));
    return ir_->struct_array_access(u32_t, buffer, word_idx);
  }

  bool hash_has_active_slots(const SNodeDescriptor &desc) {
    return desc.hash_active_slots_offset != kHashNoOffset &&
           desc.hash_active_slots_count_offset != kHashNoOffset;
  }

  bool hash_has_tombstone_count(const SNodeDescriptor &desc) {
    return desc.hash_tombstone_count_offset != kHashNoOffset;
  }

  bool hash_has_compact_child_pool(const SNodeDescriptor &desc) {
    return desc.hash_compact_child_pool_offset != kHashNoOffset &&
           desc.hash_compact_child_pool_next_offset != kHashNoOffset &&
           desc.hash_compact_child_pool_capacity > 0 &&
           desc.hash_compact_child_pool_stride > 0;
  }

  spirv::Value hash_active_slot_ptr(spirv::Value buffer,
                                    spirv::Value base_byte_offset,
                                    const SNodeDescriptor &desc,
                                    spirv::Value slot_u32) {
    return hash_u32_ptr(buffer, base_byte_offset, desc.hash_active_slots_offset,
                        slot_u32);
  }

  spirv::Value hash_payload_byte_offset(spirv::Value base_byte_offset,
                                        const SNodeDescriptor &desc,
                                        spirv::Value bucket_u32) {
    auto u32_t = ir_->u32_type();
    auto payload_base = ir_->add(
        base_byte_offset,
        ir_->uint_immediate_number(
            u32_t, static_cast<uint32_t>(desc.hash_payload_offset)));
    auto stride = ir_->uint_immediate_number(
        u32_t, static_cast<uint32_t>(desc.cell_stride));
    return ir_->add(payload_base, ir_->mul(bucket_u32, stride));
  }

  spirv::Value hash_compact_child_slot_ptr(spirv::Value buffer,
                                           spirv::Value base_byte_offset,
                                           const SNodeDescriptor &desc,
                                           spirv::Value bucket_u32) {
    return hash_u32_ptr(buffer, base_byte_offset, desc.hash_payload_offset,
                        bucket_u32);
  }

  spirv::Value hash_compact_child_used_ptr(spirv::Value buffer,
                                           spirv::Value base_byte_offset,
                                           const SNodeDescriptor &desc,
                                           spirv::Value slot) {
    auto word = ir_->make_value(spv::OpShiftRightLogical, ir_->u32_type(), slot,
                                ir_->uint_immediate_number(ir_->u32_type(), 5));
    return hash_u32_ptr(buffer, base_byte_offset,
                        desc.hash_compact_child_pool_overflow_offset + 4, word);
  }

  spirv::Value hash_compact_child_used_bit(spirv::Value slot) {
    auto u32_t = ir_->u32_type();
    auto bit_index = ir_->make_value(spv::OpBitwiseAnd, u32_t, slot,
                                     ir_->uint_immediate_number(u32_t, 31));
    return ir_->make_value(spv::OpShiftLeftLogical, u32_t,
                           ir_->uint_immediate_number(u32_t, 1), bit_index);
  }

  spirv::Value hash_allocate_child_slot(spirv::Value buffer,
                                        spirv::Value base_byte_offset,
                                        const SNodeDescriptor &desc) {
    auto u32_t = ir_->u32_type();
    auto zero = ir_->uint_immediate_number(u32_t, 0);
    auto one = ir_->uint_immediate_number(u32_t, 1);
    auto missing = ir_->uint_immediate_number(u32_t, 0xffffffffu);
    auto capacity = ir_->uint_immediate_number(
        u32_t, static_cast<uint32_t>(desc.hash_compact_child_pool_capacity));
    auto next_ptr = hash_counter_ptr(buffer, base_byte_offset,
                                     desc.hash_compact_child_pool_next_offset);
    auto cursor =
        ir_->make_value(spv::OpAtomicIAdd, u32_t, next_ptr, ir_->const_i32_one_,
                        ir_->const_i32_zero_, one);
    auto slot_var = ir_->alloca_variable(u32_t);
    auto attempts_var = ir_->alloca_variable(u32_t);
    auto result_var = ir_->alloca_variable(u32_t);
    ir_->store_variable(slot_var,
                        ir_->make_value(spv::OpUMod, u32_t, cursor, capacity));
    ir_->store_variable(attempts_var, zero);
    ir_->store_variable(result_var, missing);

    auto head = ir_->new_label();
    auto body = ir_->new_label();
    auto cont = ir_->new_label();
    auto merge = ir_->new_label();
    ir_->make_inst(spv::OpBranch, head);
    ir_->start_label(head);
    auto in_range =
        ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                        ir_->load_variable(attempts_var, u32_t), capacity);
    auto unassigned =
        ir_->make_value(spv::OpIEqual, ir_->bool_type(),
                        ir_->load_variable(result_var, u32_t), missing);
    auto searching = ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(),
                                     in_range, unassigned);
    ir_->make_inst(spv::OpLoopMerge, merge, cont, spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, searching, body, merge);

    ir_->start_label(body);
    auto slot = ir_->load_variable(slot_var, u32_t);
    auto bit = hash_compact_child_used_bit(slot);
    auto word_ptr =
        hash_compact_child_used_ptr(buffer, base_byte_offset, desc, slot);
    auto old =
        ir_->make_value(spv::OpAtomicOr, u32_t, word_ptr, ir_->const_i32_one_,
                        uniform_memory_acq_rel_semantics(), bit);
    auto was_used = ir_->make_value(spv::OpBitwiseAnd, u32_t, old, bit);
    auto won = ir_->make_value(spv::OpIEqual, ir_->bool_type(), was_used, zero);
    ir_->store_variable(
        result_var, ir_->make_value(spv::OpSelect, u32_t, won, slot, missing));
    ir_->make_inst(spv::OpBranch, cont);

    ir_->start_label(cont);
    auto next = ir_->add(slot, one);
    auto wraps =
        ir_->make_value(spv::OpIEqual, ir_->bool_type(), next, capacity);
    ir_->store_variable(
        slot_var, ir_->make_value(spv::OpSelect, u32_t, wraps, zero, next));
    ir_->store_variable(attempts_var,
                        ir_->add(ir_->load_variable(attempts_var, u32_t), one));
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(merge);
    return ir_->load_variable(result_var, u32_t);
  }

  spirv::Value hash_compact_child_pool_byte_offset(
      spirv::Value base_byte_offset,
      const SNodeDescriptor &desc,
      spirv::Value slot_u32) {
    auto u32_t = ir_->u32_type();
    auto pool_base = ir_->add(
        base_byte_offset,
        ir_->uint_immediate_number(
            u32_t,
            static_cast<uint32_t>(desc.hash_compact_child_pool_offset)));
    auto stride = ir_->uint_immediate_number(
        u32_t, static_cast<uint32_t>(desc.hash_compact_child_pool_stride));
    return ir_->add(pool_base, ir_->mul(slot_u32, stride));
  }

  // Clear the payload, mask and any alignment padding before deterministic
  // slot reuse. Keep code size independent of the block volume.
  void zero_block(spirv::Value buffer, spirv::Value address, spirv::Value bytes) {
    const auto u32 = ir_->u32_type();
    auto end = ir_->add(address, bytes);
    auto entry = ir_->current_label();
    auto head = ir_->new_label();
    auto body = ir_->new_label();
    auto next = ir_->new_label();
    auto done = ir_->new_label();
    ir_->make_inst(spv::OpBranch, head);
    ir_->start_label(head);
    auto cursor = ir_->make_phi(u32, 2);
    cursor.set_incoming(0, address, entry);
    auto more = ir_->make_value(spv::OpULessThan, ir_->bool_type(), cursor, end);
    ir_->make_inst(spv::OpLoopMerge, done, next, spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, more, body, done);
    ir_->start_label(body);
    auto word = ir_->make_value(spv::OpShiftRightLogical, u32, cursor,
                                ir_->uint_immediate_number(u32, 2));
    ir_->store_variable(ir_->struct_array_access(u32, buffer, word),
                        ir_->uint_immediate_number(u32, 0));
    ir_->make_inst(spv::OpBranch, next);
    ir_->start_label(next);
    cursor.set_incoming(1, ir_->add(cursor, ir_->uint_immediate_number(u32, 4)), next);
    ir_->make_inst(spv::OpBranch, head);
    ir_->start_label(done);
  }

  void zero_u32_region(spirv::Value buffer,
                       spirv::Value byte_offset,
                       uint32_t byte_count,
                       const char *context) {
    TI_ASSERT_INFO(byte_count % 4 == 0,
                   "{} requires 4-byte aligned byte count, got {}", context,
                   byte_count);
    auto u32_t = ir_->u32_type();
    auto zero = ir_->uint_immediate_number(u32_t, 0);
    const uint32_t num_words = byte_count / 4;
    for (uint32_t w = 0; w < num_words; ++w) {
      auto word_byte = ir_->add(byte_offset,
                                ir_->uint_immediate_number(u32_t, w * 4u));
      auto word_idx = ir_->make_value(spv::OpShiftRightLogical, u32_t,
                                      word_byte,
                                      ir_->uint_immediate_number(u32_t, 2));
      auto word_ptr = ir_->struct_array_access(u32_t, buffer, word_idx);
      ir_->store_variable(word_ptr, zero);
    }
  }

  void hash_zero_payload(spirv::Value buffer,
                         spirv::Value payload_byte_offset,
                         const SNodeDescriptor &desc) {
    zero_u32_region(buffer, payload_byte_offset,
                    static_cast<uint32_t>(desc.cell_stride),
                    "Vulkan hash payload clear");
  }

  void hash_clear_bucket_payload(spirv::Value buffer,
                                 spirv::Value base_byte_offset,
                                 const SNodeDescriptor &desc,
                                 spirv::Value bucket_u32) {
    if (hash_has_compact_child_pool(desc)) {
      auto u32_t = ir_->u32_type();
      auto zero = ir_->uint_immediate_number(u32_t, 0);
      auto slot_ptr = hash_compact_child_slot_ptr(buffer, base_byte_offset,
                                                  desc, bucket_u32);
      auto slot_plus_one = ir_->load_variable(slot_ptr, u32_t);
      ir_->store_variable(slot_ptr, zero);
      auto nonzero = ir_->make_value(spv::OpUGreaterThan, ir_->bool_type(),
                                     slot_plus_one, zero);
      auto not_busy =
          ir_->make_value(spv::OpINotEqual, ir_->bool_type(), slot_plus_one,
                          ir_->uint_immediate_number(u32_t, 0xffffffffu));
      auto has_slot = ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(),
                                      nonzero, not_busy);
      auto release = ir_->new_label();
      auto merge = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, merge,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, has_slot, release, merge);
      ir_->start_label(release);
      auto slot = ir_->sub(slot_plus_one, ir_->uint_immediate_number(u32_t, 1));
      auto bit = hash_compact_child_used_bit(slot);
      auto mask = ir_->make_value(spv::OpNot, u32_t, bit);
      auto word_ptr =
          hash_compact_child_used_ptr(buffer, base_byte_offset, desc, slot);
      (void)ir_->make_value(spv::OpAtomicAnd, u32_t, word_ptr,
                            ir_->const_i32_one_,
                            uniform_memory_acq_rel_semantics(), mask);
      ir_->make_inst(spv::OpBranch, merge);
      ir_->start_label(merge);
      return;
    }
    auto payload = hash_payload_byte_offset(base_byte_offset, desc, bucket_u32);
    hash_zero_payload(buffer, payload, desc);
  }

  void hash_device_memory_barrier() {
    ir_->make_inst(
        spv::OpMemoryBarrier, ir_->const_i32_one_,
        ir_->uint_immediate_number(
            ir_->u32_type(), spv::MemorySemanticsAcquireReleaseMask |
                                 spv::MemorySemanticsUniformMemoryMask));
  }

  spirv::Value uniform_memory_semantics(spv::MemorySemanticsMask mask) {
    return ir_->uint_immediate_number(
        ir_->i32_type(),
        static_cast<uint32_t>(mask | spv::MemorySemanticsUniformMemoryMask));
  }

  spirv::Value uniform_memory_acquire_semantics() {
    return uniform_memory_semantics(spv::MemorySemanticsAcquireMask);
  }

  spirv::Value uniform_memory_release_semantics() {
    return uniform_memory_semantics(spv::MemorySemanticsReleaseMask);
  }

  spirv::Value uniform_memory_acq_rel_semantics() {
    return uniform_memory_semantics(spv::MemorySemanticsAcquireReleaseMask);
  }

  spirv::Value hash_resolve_payload_byte_offset(
      spirv::Value buffer,
      spirv::Value base_byte_offset,
      const SNodeDescriptor &desc,
      spirv::Value bucket_u32,
      bool do_activate) {
    auto u32_t = ir_->u32_type();
    if (!hash_has_compact_child_pool(desc)) {
      return hash_payload_byte_offset(base_byte_offset, desc, bucket_u32);
    }

    auto zero = ir_->uint_immediate_number(u32_t, 0);
    auto busy = ir_->uint_immediate_number(u32_t, 0xffffffffu);
    auto ambient = ir_->add(
        base_byte_offset,
        ir_->uint_immediate_number(
            u32_t, static_cast<uint32_t>(desc.hash_ambient_offset)));
    auto result_var = ir_->alloca_variable(u32_t);
    auto slot_var = ir_->alloca_variable(u32_t);
    ir_->store_variable(result_var, ambient);

    auto slot_ptr =
        hash_compact_child_slot_ptr(buffer, base_byte_offset, desc, bucket_u32);
    ir_->store_variable(slot_var, ir_->load_variable(slot_ptr, u32_t));

    if (do_activate) {
      auto initial_slot = ir_->load_variable(slot_var, u32_t);
      auto unassigned =
          ir_->make_value(spv::OpIEqual, ir_->bool_type(), initial_slot, zero);
      spirv::Label claim_lbl = ir_->new_label();
      spirv::Label after_claim_lbl = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_claim_lbl,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, unassigned, claim_lbl,
                     after_claim_lbl);

      ir_->start_label(claim_lbl);
      auto cas_old = ir_->make_value(
          spv::OpAtomicCompareExchange, u32_t, slot_ptr,
          /*scope=*/ir_->const_i32_one_,
          /*semantics_eq=*/uniform_memory_acq_rel_semantics(),
          /*semantics_uneq=*/uniform_memory_acquire_semantics(), busy, zero);
      auto won =
          ir_->make_value(spv::OpIEqual, ir_->bool_type(), cas_old, zero);
      spirv::Label won_lbl = ir_->new_label();
      spirv::Label after_won_lbl = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_won_lbl,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, won, won_lbl, after_won_lbl);

      ir_->start_label(won_lbl);
      auto slot = hash_allocate_child_slot(buffer, base_byte_offset, desc);
      auto in_range = ir_->make_value(
          spv::OpULessThan, ir_->bool_type(), slot,
          ir_->uint_immediate_number(
              u32_t,
              static_cast<uint32_t>(desc.hash_compact_child_pool_capacity)));
      spirv::Label store_pool_lbl = ir_->new_label();
      spirv::Label overflow_lbl = ir_->new_label();
      spirv::Label after_alloc_lbl = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_alloc_lbl,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, in_range, store_pool_lbl,
                     overflow_lbl);

      ir_->start_label(store_pool_lbl);
      auto child_payload =
          hash_compact_child_pool_byte_offset(base_byte_offset, desc, slot);
      zero_u32_region(
          buffer, child_payload,
          static_cast<uint32_t>(desc.hash_compact_child_pool_stride),
          "Vulkan hash compact child pool clear");
      hash_device_memory_barrier();
      auto slot_plus_one = ir_->add(slot, ir_->uint_immediate_number(u32_t, 1));
      ir_->make_inst(spv::OpAtomicStore, slot_ptr,
                     /*scope=*/ir_->const_i32_one_,
                     /*semantics=*/uniform_memory_release_semantics(),
                     slot_plus_one);
      ir_->store_variable(result_var, child_payload);
      ir_->make_inst(spv::OpBranch, after_alloc_lbl);

      ir_->start_label(overflow_lbl);
      auto compact_overflow_ptr =
          hash_counter_ptr(buffer, base_byte_offset,
                           desc.hash_compact_child_pool_overflow_offset);
      (void)ir_->make_value(spv::OpAtomicIAdd, u32_t, compact_overflow_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics=*/ir_->const_i32_zero_,
                            ir_->uint_immediate_number(u32_t, 1));
      auto hash_overflow_ptr =
          hash_counter_ptr(buffer, base_byte_offset,
                           desc.hash_overflow_count_offset);
      (void)ir_->make_value(spv::OpAtomicIAdd, u32_t, hash_overflow_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics=*/ir_->const_i32_zero_,
                            ir_->uint_immediate_number(u32_t, 1));
      ir_->make_inst(spv::OpAtomicStore, slot_ptr,
                     /*scope=*/ir_->const_i32_one_,
                     /*semantics=*/uniform_memory_release_semantics(), zero);
      ir_->make_inst(spv::OpBranch, after_alloc_lbl);

      ir_->start_label(after_alloc_lbl);
      ir_->make_inst(spv::OpBranch, after_won_lbl);
      ir_->start_label(after_won_lbl);
      ir_->make_inst(spv::OpBranch, after_claim_lbl);

      ir_->start_label(after_claim_lbl);
      ir_->store_variable(slot_var, ir_->load_variable(slot_ptr, u32_t));
    }

    auto init_label = ir_->current_label();
    auto spin_var = ir_->alloca_variable(u32_t);
    ir_->store_variable(spin_var, zero);
    spirv::Label head = ir_->new_label();
    spirv::Label body = ir_->new_label();
    spirv::Label cont = ir_->new_label();
    spirv::Label merge = ir_->new_label();
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(head);
    auto current_slot = ir_->load_variable(slot_var, u32_t);
    auto is_busy =
        ir_->make_value(spv::OpIEqual, ir_->bool_type(), current_slot, busy);
    auto spin = ir_->load_variable(spin_var, u32_t);
    auto in_range =
        ir_->make_value(spv::OpULessThan, ir_->bool_type(), spin,
                        ir_->uint_immediate_number(u32_t, 1024));
    auto keep_waiting =
        ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), is_busy, in_range);
    ir_->make_inst(spv::OpLoopMerge, merge, cont, spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, keep_waiting, body, merge);

    ir_->start_label(body);
    ir_->store_variable(slot_var, ir_->load_variable(slot_ptr, u32_t));
    ir_->make_inst(spv::OpBranch, cont);

    ir_->start_label(cont);
    auto next_spin =
        ir_->add(ir_->load_variable(spin_var, u32_t),
                 ir_->uint_immediate_number(u32_t, 1));
    ir_->store_variable(spin_var, next_spin);
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(merge);
    auto final_slot = ir_->load_variable(slot_var, u32_t);
    auto nonzero =
        ir_->make_value(spv::OpINotEqual, ir_->bool_type(), final_slot, zero);
    auto not_busy =
        ir_->make_value(spv::OpINotEqual, ir_->bool_type(), final_slot, busy);
    auto has_slot =
        ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), nonzero, not_busy);
    auto slot_index = ir_->sub(final_slot, ir_->uint_immediate_number(u32_t, 1));
    auto child_payload =
        hash_compact_child_pool_byte_offset(base_byte_offset, desc, slot_index);
    auto resolved = ir_->make_value(spv::OpSelect, u32_t, has_slot,
                                    child_payload,
                                    ir_->load_variable(result_var, u32_t));
    (void)init_label;
    return resolved;
  }

  spirv::Value dynamic_length_ptr(spirv::Value buffer,
                                  spirv::Value parent_byte_offset,
                                  const SNodeDescriptor &desc) {
    auto u32_t = ir_->u32_type();
    auto len_byte_off = ir_->add(
        parent_byte_offset,
        ir_->uint_immediate_number(
            u32_t, (uint32_t)desc.dynamic_length_offset_in_container));
    auto len_word_idx = ir_->make_value(
        spv::OpShiftRightLogical, u32_t, len_byte_off,
        ir_->uint_immediate_number(u32_t, 2));
    return ir_->struct_array_access(u32_t, buffer, len_word_idx);
  }

  void record_capacity_overflow(int root_id,
                                const SNode *sn,
                                SparseOverflowKind kind,
                                uint32_t capacity) {
    auto u32_t = ir_->u32_type();
    mark_buffer_access(BufferType::HashOverflow,
                       BufferBind::kAccessReadWrite);
    auto diag_buffer =
        get_buffer_value(BufferType::HashOverflow, PrimitiveType::u32);
    auto diag_count_ptr =
        ir_->struct_array_access(u32_t, diag_buffer, ir_->const_i32_zero_);
    auto old_diag_count = ir_->make_value(
        spv::OpAtomicIAdd, u32_t, diag_count_ptr,
        /*scope=*/ir_->const_i32_one_,
        /*semantics=*/ir_->const_i32_zero_,
        ir_->uint_immediate_number(u32_t, 1));
    auto first_sample = ir_->make_value(
        spv::OpIEqual, ir_->bool_type(), old_diag_count,
        ir_->uint_immediate_number(u32_t, 0));
    auto sample_lbl = ir_->new_label();
    auto after_sample = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_sample,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, first_sample, sample_lbl,
                   after_sample);

    ir_->start_label(sample_lbl);
    auto store_diag = [&](uint32_t idx, uint32_t value) {
      auto ptr = ir_->struct_array_access(
          u32_t, diag_buffer, ir_->uint_immediate_number(u32_t, idx));
      ir_->store_variable(ptr, ir_->uint_immediate_number(u32_t, value));
    };
    store_diag(1, static_cast<uint32_t>(root_id));
    store_diag(2, sn ? static_cast<uint32_t>(sn->id) : 0);
    store_diag(3, capacity);
    store_diag(4, 0);
    store_diag(5, static_cast<uint32_t>(kind));
    ir_->make_inst(spv::OpBranch, after_sample);
    ir_->start_label(after_sample);
  }

  spirv::Value dynamic_cell_byte_offset(spirv::Value parent_byte_offset,
                                        const SNodeDescriptor &desc,
                                        spirv::Value index) {
    auto u32_t = ir_->u32_type();
    auto cell_stride =
        ir_->uint_immediate_number(u32_t, (uint32_t)desc.cell_stride);
    return ir_->add(parent_byte_offset, ir_->mul(index, cell_stride));
  }

  void dynamic_zero_cell(spirv::Value buffer,
                         spirv::Value parent_byte_offset,
                         const SNodeDescriptor &desc,
                         spirv::Value index) {
    if (desc.cell_stride % 4 != 0) {
      return;
    }
    zero_u32_region(buffer, dynamic_cell_byte_offset(parent_byte_offset, desc,
                                                    index),
                    static_cast<uint32_t>(desc.cell_stride),
                    "Vulkan dynamic cell clear");
  }

  void dynamic_zero_cells_range(spirv::Value buffer,
                                spirv::Value parent_byte_offset,
                                const SNodeDescriptor &desc,
                                spirv::Value begin,
                                spirv::Value end) {
    if (desc.cell_stride % 4 != 0) {
      return;
    }
    auto u32_t = ir_->u32_type();
    auto init_label = ir_->current_label();
    auto head = ir_->new_label();
    auto body = ir_->new_label();
    auto cont = ir_->new_label();
    auto merge = ir_->new_label();
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(head);
    spirv::PhiValue i = ir_->make_phi(u32_t, 2);
    i.set_incoming(0, begin, init_label);
    auto in_range = ir_->make_value(spv::OpULessThan, ir_->bool_type(), i,
                                    end);
    ir_->make_inst(spv::OpLoopMerge, merge, cont, spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, in_range, body, merge);

    ir_->start_label(body);
    dynamic_zero_cell(buffer, parent_byte_offset, desc, i);
    ir_->make_inst(spv::OpBranch, cont);

    ir_->start_label(cont);
    auto next = ir_->add(i, ir_->uint_immediate_number(u32_t, 1));
    i.set_incoming(1, next, ir_->current_label());
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(merge);
  }

  void dynamic_zero_all_cells(spirv::Value buffer,
                              spirv::Value parent_byte_offset,
                              const SNodeDescriptor &desc) {
    auto byte_count = static_cast<uint32_t>(
        desc.cell_stride * desc.snode->num_cells_per_container);
    if (byte_count % 4 != 0) {
      return;
    }
    zero_u32_region(buffer, parent_byte_offset, byte_count,
                    "Vulkan dynamic data clear");
  }

  void dynamic_activate_cells(spirv::Value buffer,
                              spirv::Value parent_byte_offset,
                              int root_id,
                              const SNode *sn,
                              const SNodeDescriptor &desc,
                              spirv::Value len_ptr,
                              spirv::Value index) {
    auto u32_t = ir_->u32_type();
    const uint32_t capacity =
        static_cast<uint32_t>(sn->num_cells_per_container);
    auto cap = ir_->uint_immediate_number(u32_t, capacity);
    auto in_range =
        ir_->make_value(spv::OpULessThan, ir_->bool_type(), index, cap);
    auto activate_label = ir_->new_label();
    auto overflow_label = ir_->new_label();
    auto after_activate = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_activate,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, in_range, activate_label,
                   overflow_label);

    ir_->start_label(activate_label);
    auto index_plus_one = ir_->add(index, ir_->uint_immediate_number(u32_t, 1));
    auto old_len = ir_->make_value(spv::OpAtomicUMax, u32_t, len_ptr,
                                   /*scope=*/ir_->const_i32_one_,
                                   /*semantics=*/ir_->const_i32_zero_,
                                   index_plus_one);
    auto grew = ir_->make_value(spv::OpULessThan, ir_->bool_type(), old_len,
                                index_plus_one);
    auto zero_label = ir_->new_label();
    auto after_zero = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_zero,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, grew, zero_label, after_zero);
    ir_->start_label(zero_label);
    // H4.13: range-zero is unsafe under parallel random activation. A
    // high-index thread can otherwise clear lower-index child payloads that
    // were already written in the same kernel. Initial root-buffer zeroing
    // and dynamic deactivate cover holes; here only the newly visible cell is
    // cleared before it is used by this invocation.
    dynamic_zero_cell(buffer, parent_byte_offset, desc, index);
    hash_device_memory_barrier();
    ir_->make_inst(spv::OpBranch, after_zero);
    ir_->start_label(after_zero);
    ir_->make_inst(spv::OpBranch, after_activate);

    ir_->start_label(overflow_label);
    record_capacity_overflow(root_id, sn, SparseOverflowKind::Dynamic, capacity);
    ir_->make_inst(spv::OpBranch, after_activate);
    ir_->start_label(after_activate);
  }

  spirv::Value hash_load_stable_state(spirv::Value state_ptr) {
    auto u32_t = ir_->u32_type();
    return ir_->make_value(spv::OpAtomicLoad, u32_t, state_ptr,
                           /*scope=*/ir_->const_i32_one_,
                           /*semantics=*/uniform_memory_acquire_semantics());
  }

  spirv::Value hash_wait_non_busy_state(spirv::Value state_ptr) {
    auto u32_t = ir_->u32_type();
    auto state_var = ir_->alloca_variable(u32_t);
    auto spin_var = ir_->alloca_variable(u32_t);
    ir_->store_variable(state_var, hash_load_stable_state(state_ptr));
    ir_->store_variable(spin_var, ir_->uint_immediate_number(u32_t, 0));

    spirv::Label head = ir_->new_label();
    spirv::Label body = ir_->new_label();
    spirv::Label cont = ir_->new_label();
    spirv::Label merge = ir_->new_label();
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(head);
    auto state = ir_->load_variable(state_var, u32_t);
    auto busy = ir_->make_value(
        spv::OpIEqual, ir_->bool_type(), state,
        ir_->uint_immediate_number(u32_t, 1));
    auto spin = ir_->load_variable(spin_var, u32_t);
    auto in_range =
        ir_->make_value(spv::OpULessThan, ir_->bool_type(), spin,
                        ir_->uint_immediate_number(u32_t, 1024));
    auto keep_waiting =
        ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), busy, in_range);
    ir_->make_inst(spv::OpLoopMerge, merge, cont, spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, keep_waiting, body, merge);

    ir_->start_label(body);
    ir_->store_variable(state_var, hash_load_stable_state(state_ptr));
    ir_->make_inst(spv::OpBranch, cont);

    ir_->start_label(cont);
    auto next_spin = ir_->add(ir_->load_variable(spin_var, u32_t),
                              ir_->uint_immediate_number(u32_t, 1));
    ir_->store_variable(spin_var, next_spin);
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(merge);
    return ir_->load_variable(state_var, u32_t);
  }

  void hash_publish_bucket(spirv::Value buffer,
                           spirv::Value base_byte_offset,
                           const SNodeDescriptor &desc,
                           spirv::Value bucket_u32,
                           spirv::Value key_u32,
                           spirv::Value reused_tombstone) {
    auto u32_t = ir_->u32_type();
    auto key_ptr = hash_key_ptr(buffer, base_byte_offset, desc, bucket_u32);
    ir_->store_variable(key_ptr, key_u32);
    hash_clear_bucket_payload(buffer, base_byte_offset, desc, bucket_u32);
    hash_device_memory_barrier();
    auto state_ptr = hash_state_ptr(buffer, base_byte_offset, desc, bucket_u32);
    ir_->make_inst(spv::OpAtomicStore, state_ptr,
                   /*scope=*/ir_->const_i32_one_,
                   /*semantics=*/uniform_memory_release_semantics(),
                   ir_->uint_immediate_number(u32_t, 2));
    auto count_ptr =
        hash_counter_ptr(buffer, base_byte_offset, desc.hash_active_count_offset);
    (void)ir_->make_value(spv::OpAtomicIAdd, u32_t, count_ptr,
                          /*scope=*/ir_->const_i32_one_,
                          /*semantics=*/ir_->const_i32_zero_,
                          ir_->uint_immediate_number(u32_t, 1));
    if (hash_has_active_slots(desc)) {
      auto should_append =
          ir_->make_value(spv::OpLogicalNot, ir_->bool_type(),
                          reused_tombstone);
      spirv::Label append_slot = ir_->new_label();
      spirv::Label after_append = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_append,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, should_append, append_slot,
                     after_append);
      ir_->start_label(append_slot);
      auto slots_count_ptr = hash_counter_ptr(
          buffer, base_byte_offset, desc.hash_active_slots_count_offset);
      auto slot = ir_->make_value(spv::OpAtomicIAdd, u32_t, slots_count_ptr,
                                  /*scope=*/ir_->const_i32_one_,
                                  /*semantics=*/ir_->const_i32_zero_,
                                  ir_->uint_immediate_number(u32_t, 1));
      auto in_range = ir_->make_value(
          spv::OpULessThan, ir_->bool_type(), slot,
          ir_->uint_immediate_number(
              u32_t, static_cast<uint32_t>(desc.hash_table_capacity)));
      spirv::Label store_slot = ir_->new_label();
      spirv::Label after_slot = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_slot,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, in_range, store_slot,
                     after_slot);
      ir_->start_label(store_slot);
      auto slot_ptr = hash_active_slot_ptr(buffer, base_byte_offset, desc, slot);
      ir_->store_variable(slot_ptr, bucket_u32);
      ir_->make_inst(spv::OpBranch, after_slot);
      ir_->start_label(after_slot);
      ir_->make_inst(spv::OpBranch, after_append);
      ir_->start_label(after_append);
    }
    if (hash_has_tombstone_count(desc)) {
      spirv::Label dec_tombstone = ir_->new_label();
      spirv::Label after_dec = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_dec,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, reused_tombstone,
                     dec_tombstone, after_dec);
      ir_->start_label(dec_tombstone);
      auto tombstone_ptr = hash_counter_ptr(
          buffer, base_byte_offset, desc.hash_tombstone_count_offset);
      (void)ir_->make_value(spv::OpAtomicISub, u32_t, tombstone_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics=*/ir_->const_i32_zero_,
                            ir_->uint_immediate_number(u32_t, 1));
      ir_->make_inst(spv::OpBranch, after_dec);
      ir_->start_label(after_dec);
    }
  }

  spirv::Value hash_find_bucket(spirv::Value base_byte_offset,
                                int root_id,
                                const SNode *sn,
                                spirv::Value key_u32) {
    const auto &desc =
        compiled_structs_[root_id].snode_descriptors.at(sn->id);
    auto buffer = container_buffer_value(sn, root_id);
    auto u32_t = ir_->u32_type();
    auto cap = ir_->uint_immediate_number(
        u32_t, static_cast<uint32_t>(desc.hash_table_capacity));
    auto mask = ir_->uint_immediate_number(
        u32_t, static_cast<uint32_t>(desc.hash_table_capacity - 1));
    auto start =
        ir_->make_value(spv::OpBitwiseAnd, u32_t, hash_mix_u32(key_u32), mask);

    auto result_var = ir_->alloca_variable(u32_t);
    auto step_var = ir_->alloca_variable(u32_t);
    ir_->store_variable(result_var, cap);
    ir_->store_variable(step_var, ir_->uint_immediate_number(u32_t, 0));

    spirv::Label head = ir_->new_label();
    spirv::Label body = ir_->new_label();
    spirv::Label cont = ir_->new_label();
    spirv::Label merge = ir_->new_label();
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(head);
    auto step = ir_->load_variable(step_var, u32_t);
    auto result = ir_->load_variable(result_var, u32_t);
    auto in_range =
        ir_->make_value(spv::OpULessThan, ir_->bool_type(), step, cap);
    auto not_found =
        ir_->make_value(spv::OpIEqual, ir_->bool_type(), result, cap);
    auto keep_going =
        ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), in_range,
                        not_found);
    ir_->make_inst(spv::OpLoopMerge, merge, cont, spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, keep_going, body, merge);

    ir_->start_label(body);
    auto bucket = ir_->make_value(spv::OpBitwiseAnd, u32_t,
                                  ir_->add(start, step), mask);
    auto state_ptr = hash_state_ptr(buffer, base_byte_offset, desc, bucket);
    auto state = hash_wait_non_busy_state(state_ptr);
    auto empty = ir_->make_value(
        spv::OpIEqual, ir_->bool_type(), state,
        ir_->uint_immediate_number(u32_t, 0));
    auto occupied = ir_->make_value(
        spv::OpIEqual, ir_->bool_type(), state,
        ir_->uint_immediate_number(u32_t, 2));

    spirv::Label absent_lbl = ir_->new_label();
    spirv::Label non_empty_lbl = ir_->new_label();
    spirv::Label after_state = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_state,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, empty, absent_lbl,
                   non_empty_lbl);

    ir_->start_label(absent_lbl);
    ir_->store_variable(step_var, cap);
    ir_->make_inst(spv::OpBranch, after_state);

    ir_->start_label(non_empty_lbl);
    spirv::Label occ_lbl = ir_->new_label();
    spirv::Label after_occ = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_occ,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, occupied, occ_lbl, after_occ);

    ir_->start_label(occ_lbl);
    hash_device_memory_barrier();
    auto key_ptr = hash_key_ptr(buffer, base_byte_offset, desc, bucket);
    auto stored_key = ir_->load_variable(key_ptr, u32_t);
    auto key_eq =
        ir_->make_value(spv::OpIEqual, ir_->bool_type(), stored_key, key_u32);
    spirv::Label found_lbl = ir_->new_label();
    spirv::Label after_key = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_key,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, key_eq, found_lbl, after_key);
    ir_->start_label(found_lbl);
    ir_->store_variable(result_var, bucket);
    ir_->store_variable(step_var, cap);
    ir_->make_inst(spv::OpBranch, after_key);
    ir_->start_label(after_key);
    ir_->make_inst(spv::OpBranch, after_occ);

    ir_->start_label(after_occ);
    ir_->make_inst(spv::OpBranch, after_state);

    ir_->start_label(after_state);
    ir_->make_inst(spv::OpBranch, cont);

    ir_->start_label(cont);
    auto next_step =
        ir_->add(ir_->load_variable(step_var, u32_t),
                 ir_->uint_immediate_number(u32_t, 1));
    ir_->store_variable(step_var, next_step);
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(merge);
    return ir_->load_variable(result_var, u32_t);
  }

  spirv::Value hash_find_or_insert_bucket(spirv::Value base_byte_offset,
                                          int root_id,
                                          const SNode *sn,
                                          spirv::Value key_u32) {
    const auto &desc =
        compiled_structs_[root_id].snode_descriptors.at(sn->id);
    auto buffer = container_buffer_value(sn, root_id);
    auto u32_t = ir_->u32_type();
    auto cap = ir_->uint_immediate_number(
        u32_t, static_cast<uint32_t>(desc.hash_table_capacity));
    auto mask = ir_->uint_immediate_number(
        u32_t, static_cast<uint32_t>(desc.hash_table_capacity - 1));

    auto result_var = ir_->alloca_variable(u32_t);
    auto existing = hash_find_bucket(base_byte_offset, root_id, sn, key_u32);
    ir_->store_variable(result_var, existing);
    auto need_insert =
        ir_->make_value(spv::OpIEqual, ir_->bool_type(), existing, cap);

    spirv::Label insert_lbl = ir_->new_label();
    spirv::Label merge_lbl = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, merge_lbl,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, need_insert, insert_lbl,
                   merge_lbl);

    ir_->start_label(insert_lbl);
    auto start =
        ir_->make_value(spv::OpBitwiseAnd, u32_t, hash_mix_u32(key_u32), mask);
    auto step_var = ir_->alloca_variable(u32_t);
    ir_->store_variable(step_var, ir_->uint_immediate_number(u32_t, 0));

    spirv::Label head = ir_->new_label();
    spirv::Label body = ir_->new_label();
    spirv::Label cont = ir_->new_label();
    spirv::Label loop_merge = ir_->new_label();
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(head);
    auto step = ir_->load_variable(step_var, u32_t);
    auto result = ir_->load_variable(result_var, u32_t);
    auto in_range =
        ir_->make_value(spv::OpULessThan, ir_->bool_type(), step, cap);
    auto not_done =
        ir_->make_value(spv::OpIEqual, ir_->bool_type(), result, cap);
    auto keep_going =
        ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), in_range,
                        not_done);
    ir_->make_inst(spv::OpLoopMerge, loop_merge, cont,
                   spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, keep_going, body, loop_merge);

    ir_->start_label(body);
    auto bucket = ir_->make_value(spv::OpBitwiseAnd, u32_t,
                                  ir_->add(start, step), mask);
    auto state_ptr = hash_state_ptr(buffer, base_byte_offset, desc, bucket);
    auto state = hash_wait_non_busy_state(state_ptr);
    auto empty = ir_->make_value(
        spv::OpIEqual, ir_->bool_type(), state,
        ir_->uint_immediate_number(u32_t, 0));
    auto tombstone = ir_->make_value(
        spv::OpIEqual, ir_->bool_type(), state,
        ir_->uint_immediate_number(u32_t, 3));
    auto candidate = ir_->make_value(spv::OpLogicalOr, ir_->bool_type(), empty,
                                     tombstone);

    spirv::Label candidate_lbl = ir_->new_label();
    spirv::Label after_candidate = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_candidate,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, candidate, candidate_lbl,
                   after_candidate);

    ir_->start_label(candidate_lbl);
    auto expected = ir_->make_value(
        spv::OpSelect, u32_t, tombstone,
        ir_->uint_immediate_number(u32_t, 3),
        ir_->uint_immediate_number(u32_t, 0));
    auto cas_old = ir_->make_value(
        spv::OpAtomicCompareExchange, u32_t, state_ptr,
        /*scope=*/ir_->const_i32_one_,
        /*semantics_eq=*/uniform_memory_acq_rel_semantics(),
        /*semantics_uneq=*/uniform_memory_acquire_semantics(),
        ir_->uint_immediate_number(u32_t, 1), expected);
    auto won =
        ir_->make_value(spv::OpIEqual, ir_->bool_type(), cas_old, expected);
    spirv::Label won_lbl = ir_->new_label();
    spirv::Label lost_lbl = ir_->new_label();
    spirv::Label after_claim = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_claim,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, won, won_lbl, lost_lbl);

    ir_->start_label(won_lbl);
    hash_publish_bucket(buffer, base_byte_offset, desc, bucket, key_u32,
                        tombstone);
    ir_->store_variable(result_var, bucket);
    auto canonical = hash_find_bucket(base_byte_offset, root_id, sn, key_u32);
    auto canonical_found =
        ir_->make_value(spv::OpULessThan, ir_->bool_type(), canonical, cap);
    auto different_bucket =
        ir_->make_value(spv::OpINotEqual, ir_->bool_type(), canonical, bucket);
    auto duplicate =
        ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), canonical_found,
                        different_bucket);
    spirv::Label duplicate_lbl = ir_->new_label();
    spirv::Label after_duplicate = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_duplicate,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, duplicate, duplicate_lbl,
                   after_duplicate);

    ir_->start_label(duplicate_lbl);
    hash_clear_bucket_payload(buffer, base_byte_offset, desc, bucket);
    ir_->make_inst(spv::OpAtomicStore, state_ptr,
                   /*scope=*/ir_->const_i32_one_,
                   /*semantics=*/uniform_memory_release_semantics(),
                   ir_->uint_immediate_number(u32_t, 3));
    auto count_ptr =
        hash_counter_ptr(buffer, base_byte_offset, desc.hash_active_count_offset);
    (void)ir_->make_value(spv::OpAtomicIAdd, u32_t, count_ptr,
                          /*scope=*/ir_->const_i32_one_,
                          /*semantics=*/ir_->const_i32_zero_,
                          ir_->uint_immediate_number(u32_t, 0xffffffffu));
    if (hash_has_tombstone_count(desc)) {
      auto tombstone_ptr = hash_counter_ptr(
          buffer, base_byte_offset, desc.hash_tombstone_count_offset);
      (void)ir_->make_value(spv::OpAtomicIAdd, u32_t, tombstone_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics=*/ir_->const_i32_zero_,
                            ir_->uint_immediate_number(u32_t, 1));
    }
    ir_->store_variable(result_var, canonical);
    ir_->make_inst(spv::OpBranch, after_duplicate);

    ir_->start_label(after_duplicate);
    ir_->make_inst(spv::OpBranch, after_claim);

    ir_->start_label(lost_lbl);
    auto retry = hash_find_bucket(base_byte_offset, root_id, sn, key_u32);
    auto retry_found =
        ir_->make_value(spv::OpINotEqual, ir_->bool_type(), retry, cap);
    spirv::Label retry_found_lbl = ir_->new_label();
    spirv::Label after_retry = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_retry,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, retry_found, retry_found_lbl,
                   after_retry);
    ir_->start_label(retry_found_lbl);
    ir_->store_variable(result_var, retry);
    ir_->make_inst(spv::OpBranch, after_retry);
    ir_->start_label(after_retry);
    ir_->make_inst(spv::OpBranch, after_claim);

    ir_->start_label(after_claim);
    ir_->make_inst(spv::OpBranch, after_candidate);
    ir_->start_label(after_candidate);
    ir_->make_inst(spv::OpBranch, cont);

    ir_->start_label(cont);
    auto next_step =
        ir_->add(ir_->load_variable(step_var, u32_t),
                 ir_->uint_immediate_number(u32_t, 1));
    ir_->store_variable(step_var, next_step);
    ir_->make_inst(spv::OpBranch, head);

    ir_->start_label(loop_merge);
    auto final_result = ir_->load_variable(result_var, u32_t);
    auto overflow =
        ir_->make_value(spv::OpIEqual, ir_->bool_type(), final_result, cap);
    spirv::Label overflow_lbl = ir_->new_label();
    spirv::Label after_overflow = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_overflow,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, overflow, overflow_lbl,
                   after_overflow);
    ir_->start_label(overflow_lbl);
    auto overflow_ptr = hash_counter_ptr(buffer, base_byte_offset,
                                         desc.hash_overflow_count_offset);
    (void)ir_->make_value(spv::OpAtomicIAdd, u32_t, overflow_ptr,
                          /*scope=*/ir_->const_i32_one_,
                          /*semantics=*/ir_->const_i32_zero_,
                          ir_->uint_immediate_number(u32_t, 1));
    if (sn->parent != nullptr && sn->parent->type != SNodeType::root) {
      mark_buffer_access(BufferType::HashOverflow,
                         BufferBind::kAccessReadWrite);
      auto diag_buffer =
          get_buffer_value(BufferType::HashOverflow, PrimitiveType::u32);
      auto diag_count_ptr =
          ir_->struct_array_access(u32_t, diag_buffer, ir_->const_i32_zero_);
      auto old_diag_count = ir_->make_value(
          spv::OpAtomicIAdd, u32_t, diag_count_ptr,
          /*scope=*/ir_->const_i32_one_,
          /*semantics=*/ir_->const_i32_zero_,
          ir_->uint_immediate_number(u32_t, 1));
      auto first_sample = ir_->make_value(
          spv::OpIEqual, ir_->bool_type(), old_diag_count,
          ir_->uint_immediate_number(u32_t, 0));
      auto sample_lbl = ir_->new_label();
      auto after_sample = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_sample,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, first_sample, sample_lbl,
                     after_sample);

      ir_->start_label(sample_lbl);
      auto store_diag = [&](uint32_t idx, spirv::Value value) {
        auto ptr = ir_->struct_array_access(
            u32_t, diag_buffer, ir_->uint_immediate_number(u32_t, idx));
        ir_->store_variable(ptr, value);
      };
      store_diag(1, ir_->uint_immediate_number(u32_t,
                                               static_cast<uint32_t>(root_id)));
      store_diag(2, ir_->uint_immediate_number(
                        u32_t, static_cast<uint32_t>(sn->id)));
      auto active_ptr =
          hash_counter_ptr(buffer, base_byte_offset,
                           desc.hash_active_count_offset);
      store_diag(3, ir_->load_variable(active_ptr, u32_t));
      spirv::Value tombstones = ir_->uint_immediate_number(u32_t, 0);
      if (hash_has_tombstone_count(desc)) {
        auto tombstone_ptr =
            hash_counter_ptr(buffer, base_byte_offset,
                             desc.hash_tombstone_count_offset);
        tombstones = ir_->load_variable(tombstone_ptr, u32_t);
      }
      store_diag(4, tombstones);
      ir_->make_inst(spv::OpBranch, after_sample);
      ir_->start_label(after_sample);
    }
    ir_->make_inst(spv::OpBranch, after_overflow);
    ir_->start_label(after_overflow);
    ir_->make_inst(spv::OpBranch, merge_lbl);

    ir_->start_label(merge_lbl);
    return ir_->load_variable(result_var, u32_t);
  }

  spirv::Value hash_lookup_or_activate(spirv::Value parent_byte_offset,
                                       int root_id,
                                       const SNode *sn,
                                       spirv::Value index_u32,
                                       bool do_activate) {
    mark_buffer_access(container_buffer_info(sn, root_id),
                       do_activate ? BufferBind::kAccessReadWrite
                                   : BufferBind::kAccessRead);
    const auto &desc =
        compiled_structs_[root_id].snode_descriptors.at(sn->id);
    auto u32_t = ir_->u32_type();
    auto key_u32 = ir_->cast(u32_t, index_u32);
    auto cap = ir_->uint_immediate_number(
        u32_t, static_cast<uint32_t>(desc.hash_table_capacity));
    auto bucket = do_activate
                      ? hash_find_or_insert_bucket(parent_byte_offset, root_id,
                                                   sn, key_u32)
                      : hash_find_bucket(parent_byte_offset, root_id, sn,
                                         key_u32);
    auto found = ir_->make_value(spv::OpULessThan, ir_->bool_type(), bucket,
                                 cap);
    auto buffer = container_buffer_value(sn, root_id);
    auto ambient = ir_->add(
        parent_byte_offset,
        ir_->uint_immediate_number(
            u32_t, static_cast<uint32_t>(desc.hash_ambient_offset)));
    auto result_var = ir_->alloca_variable(u32_t);
    ir_->store_variable(result_var, ambient);

    spirv::Label found_lbl = ir_->new_label();
    spirv::Label after_found = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_found,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, found, found_lbl, after_found);
    ir_->start_label(found_lbl);
    auto payload = hash_resolve_payload_byte_offset(
        buffer, parent_byte_offset, desc, bucket, do_activate);
    ir_->store_variable(result_var, payload);
    ir_->make_inst(spv::OpBranch, after_found);
    ir_->start_label(after_found);
    return ir_->load_variable(result_var, u32_t);
  }

  spirv::Value hash_is_active(spirv::Value parent_byte_offset,
                              int root_id,
                              const SNode *sn,
                              spirv::Value index_u32) {
    mark_buffer_access(container_buffer_info(sn, root_id),
                       BufferBind::kAccessRead);
    const auto &desc =
        compiled_structs_[root_id].snode_descriptors.at(sn->id);
    auto u32_t = ir_->u32_type();
    auto key_u32 = ir_->cast(u32_t, index_u32);
    auto bucket = hash_find_bucket(parent_byte_offset, root_id, sn, key_u32);
    auto cap = ir_->uint_immediate_number(
        u32_t, static_cast<uint32_t>(desc.hash_table_capacity));
    return ir_->make_value(spv::OpULessThan, ir_->bool_type(), bucket, cap);
  }

  void hash_deactivate(spirv::Value parent_byte_offset,
                       int root_id,
                       const SNode *sn,
                       spirv::Value index_u32) {
    mark_buffer_access(container_buffer_info(sn, root_id),
                       BufferBind::kAccessReadWrite);
    const auto &desc =
        compiled_structs_[root_id].snode_descriptors.at(sn->id);
    auto buffer = container_buffer_value(sn, root_id);
    auto u32_t = ir_->u32_type();
    auto key_u32 = ir_->cast(u32_t, index_u32);
    auto cap = ir_->uint_immediate_number(
        u32_t, static_cast<uint32_t>(desc.hash_table_capacity));
    auto bucket = hash_find_bucket(parent_byte_offset, root_id, sn, key_u32);
    auto found = ir_->make_value(spv::OpULessThan, ir_->bool_type(), bucket,
                                 cap);

    spirv::Label found_lbl = ir_->new_label();
    spirv::Label after_found = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_found,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, found, found_lbl, after_found);

    ir_->start_label(found_lbl);
    auto state_ptr = hash_state_ptr(buffer, parent_byte_offset, desc, bucket);
    auto cas_old = ir_->make_value(
        spv::OpAtomicCompareExchange, u32_t, state_ptr,
        /*scope=*/ir_->const_i32_one_,
        /*semantics_eq=*/uniform_memory_acq_rel_semantics(),
        /*semantics_uneq=*/uniform_memory_acquire_semantics(),
        ir_->uint_immediate_number(u32_t, 1),
        ir_->uint_immediate_number(u32_t, 2));
    auto won = ir_->make_value(
        spv::OpIEqual, ir_->bool_type(), cas_old,
        ir_->uint_immediate_number(u32_t, 2));

    spirv::Label won_lbl = ir_->new_label();
    spirv::Label after_won = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, after_won,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, won, won_lbl, after_won);
    ir_->start_label(won_lbl);
    hash_clear_bucket_payload(buffer, parent_byte_offset, desc, bucket);
    ir_->make_inst(spv::OpAtomicStore, state_ptr,
                   /*scope=*/ir_->const_i32_one_,
                   /*semantics=*/uniform_memory_release_semantics(),
                   ir_->uint_immediate_number(u32_t, 3));
    auto count_ptr =
        hash_counter_ptr(buffer, parent_byte_offset, desc.hash_active_count_offset);
    (void)ir_->make_value(spv::OpAtomicIAdd, u32_t, count_ptr,
                          /*scope=*/ir_->const_i32_one_,
                          /*semantics=*/ir_->const_i32_zero_,
                          ir_->uint_immediate_number(u32_t, 0xffffffffu));
    if (hash_has_tombstone_count(desc)) {
      auto tombstone_ptr = hash_counter_ptr(
          buffer, parent_byte_offset, desc.hash_tombstone_count_offset);
      (void)ir_->make_value(spv::OpAtomicIAdd, u32_t, tombstone_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics=*/ir_->const_i32_zero_,
                            ir_->uint_immediate_number(u32_t, 1));
    }
    ir_->make_inst(spv::OpBranch, after_won);
    ir_->start_label(after_won);
    ir_->make_inst(spv::OpBranch, after_found);

    ir_->start_label(after_found);
  }

  // ----------------------------------------------------------------------
  // Phase 2b: pointer SNode helpers (vulkan_sparse_experimental).
  //
  // The container at `parent_ptr + 4*i` stores a u32 slot value:
  //   slot == 0      -> cell is inactive
  //   slot == k+1    -> cell currently maps to pool index k
  //
  // Pool data and the bump watermark live at fixed absolute offsets in the
  // root buffer (see snode_struct_compiler.cpp). On activate we bump the
  // watermark and CAS the slot; on read we just translate slot to pool
  // address. Per-cell deactivate writes 0 to the slot but never recycles
  // the pool entry -- whole-pool reset goes through the device allocator's
  // clear_all() (Phase 2c hook).
  // ----------------------------------------------------------------------

  // Translate a u32 byte offset into root buffer to a u32 slot pointer.
  spirv::Value pointer_slot_ptr(spirv::Value root_buffer_u32,
                                spirv::Value parent_byte_offset,
                                spirv::Value index_u32) {
    auto u32_t = ir_->u32_type();
    // word_offset = parent_byte_offset / 4 + index
    auto parent_word = ir_->make_value(
        spv::OpShiftRightLogical, u32_t, parent_byte_offset,
        ir_->uint_immediate_number(u32_t, 2));
    auto slot_word_idx = ir_->add(parent_word, index_u32);
    return ir_->struct_array_access(u32_t, root_buffer_u32, slot_word_idx);
  }

  // Returns the byte offset (in root buffer) of cell `index_u32` in the
  // pointer SNode `sn`. If `do_activate` is true, atomically allocates a
  // pool slot when the cell is currently inactive. If `do_activate` is
  // false and the cell is inactive, returns the pool's cell-0 address as a
  // safe fallback (matches LLVM's "ambient_elements" semantics for the
  // smoke-test purpose; reads of inactive cells are user error).
  spirv::Value pointer_lookup_or_activate(spirv::Value parent_byte_offset,
                                          int root_id,
                                          const SNode *sn,
                                          spirv::Value index_u32,
                                          bool do_activate,
                                          spirv::Value *chunk_idx_out =
                                              nullptr) {
    // 路线 B B-1/B-4：通过 SpirvAllocatorContract 间接读 pointer SNode 的池
    // 元数据。SNodeDescriptor 不再存 pointer_* 字段（B-4 已删除），contract
    // 是 pool/watermark/freelist/ambient 的唯一来源。
    const auto &contract =
        compiled_structs_[root_id].pointer_contracts.at(sn->id);

    mark_buffer_access(container_buffer_info(sn, root_id),
               do_activate ? BufferBind::kAccessReadWrite
                     : BufferBind::kAccessRead);
    if (contract.pool_buffer_binding_id >= 0) {
      mark_buffer_access(BufferInfo(BufferType::NodeAllocatorPool,
                    contract.pool_buffer_binding_id),
               do_activate ? BufferBind::kAccessReadWrite
                     : BufferBind::kAccessRead);
    }

    auto u32_t = ir_->u32_type();
    // B-3.c-2（2026-05）：parent_byte_offset 寻址在 sn 的容器 buffer 里
    // （= sn 最近 pointer 祖先的独立池，或 root）。OFF 默认无 pointer 祖
    // 先有 binding_id>=0，等价于 root buffer。变量名保留 root_buffer 以
    // 减小本次 diff，但实际语义为 "parent container buffer"。
    auto root_buffer = container_buffer_value(sn, root_id);
    // B-3.c-1（2026-05）：sn 自身池的元数据 + pool_data + ambient 在 ON
    // 时位于 sn 自身的独立 NodeAllocatorPool buffer（B-3.c-2 把
    // pool_data + ambient 一并移入）；OFF 时退化为 root buffer。
    // Read-only lookup only reads the parent slots. Declare the u32 payload
    // metadata view only for allocating paths; otherwise it can survive in the
    // binding manifest after SPIR-V DCE removes it (e.g. an i64-only reader).
    auto pool_meta_buffer =
        do_activate && !contract.deterministic_slot &&
                contract.pool_buffer_binding_id >= 0
            ? get_buffer_value(
                  BufferInfo(BufferType::NodeAllocatorPool,
                             contract.pool_buffer_binding_id),
                  PrimitiveType::u32)
            : root_buffer;

    auto idx_u32 = ir_->cast(u32_t, index_u32);
    auto slot_ptr =
        pointer_slot_ptr(root_buffer, parent_byte_offset, idx_u32);

    spirv::Value final_slot;
    if (do_activate) {
      // C-9 (2026-05): deterministic-slot 路径（详见规划 §14）。layout 端
      // 已确认 pool_capacity >= worst_capacity 且 allocator_kind == Bump，
      // 因此 `new_slot = idx_u32 + 1` ∈ [1, pool_capacity] 唯一对应一个
      // 池 slot，互不冲突。所有并发线程对同一 outer cell 计算同一 new_slot，
      // 直接原子发布；所有竞争者写入同一值，因此 `final_slot = new_slot`
      // 永远正确。无 spin、无
      // watermark、无 freelist；与 G10-P1 的 64-way single-slot spin-loop
      // device-lost 完全脱钩。
      if (contract.deterministic_slot) {
        auto new_slot =
            ir_->add(idx_u32, ir_->uint_immediate_number(u32_t, 1));
        // The pool is zeroed on materialization and deterministic deactivate.
        // Publishing a stable slot directly avoids same-subgroup BUSY spin
        // deadlocks when many lanes activate the same pointer cell.
        ir_->make_inst(spv::OpAtomicStore, slot_ptr,
                       /*scope=*/ir_->const_i32_one_,
                       /*semantics=*/ir_->const_i32_zero_, new_slot);
        final_slot = new_slot;
      } else
      // B-2.b（2026-05）：原 #if TI_VULKAN_POINTER_CAS_MARKER 下放为运行时
      // contract.alloc_protocol 分支，与 layout 路径同源于 CompileConfig
      // 上的 vulkan_pointer_cas_marker。CasMarker 路径与原宏-ON 路径字节等价；
      // Legacy 路径与原宏-OFF (vanilla 1.7.4 atomicIAdd-first) 字节等价。
      if (contract.alloc_protocol ==
          SpirvAllocatorContract::AllocProtocol::CasMarker) {
      // ----------------------------------------------------------------
      // G1.a: race-correct alloc protocol (CAS-marker-first).
      //
      // Old protocol (kept as fallback when the macro is undefined):
      //   atomicIAdd(watermark, 1)  -- always consumes a pool slot per
      //                                 racing thread, even though only
      //                                 one thread can win the slot CAS.
      //   atomicCAS(slot, 0, new)   -- losers' new_slot is wasted.
      //
      // New protocol:
      //   1. atomicCAS(slot, 0, BUSY): races for the right to allocate.
      //      Winner sees prior == 0; losers see prior == BUSY (someone
      //      claimed but not finished) or prior >= 1 (someone finished).
      //   2. Winner: atomicIAdd(watermark, 1) ONCE -> compute new_slot
      //      (or 0 if pool full); atomicStore(slot, new_slot).
      //   3. Loser: structured spin-loop on atomicLoad(slot) until value
      //      is no longer BUSY; consume that value.
      //
      // NOTE: the legacy code also had an OUTER non-atomic load
      // ("cur_slot") to skip the CAS for already-active slots. With BUSY
      // now in the value space, a non-atomic read can return BUSY and a
      // raw "use" of that value yields BUSY-1 = 0xFFFFFFFE which causes
      // OOB pool writes. The CAS-marker protocol replaces both branches
      // with a single CAS that handles all 3 states (0 / BUSY / resolved).
      // ----------------------------------------------------------------
      auto busy_v = ir_->uint_immediate_number(u32_t, 0xFFFFFFFFu);
      auto zero_v = ir_->uint_immediate_number(u32_t, 0);
      auto cap_v = ir_->uint_immediate_number(
          u32_t, contract.pool_capacity);

      // Step 1: stake a claim with BUSY marker.
      auto cas_marker = ir_->make_value(
          spv::OpAtomicCompareExchange, u32_t, slot_ptr,
          /*scope=*/ir_->const_i32_one_,
          /*semantics_eq=*/ir_->const_i32_zero_,
          /*semantics_uneq=*/ir_->const_i32_zero_, busy_v, zero_v);
      auto we_won = ir_->make_value(spv::OpIEqual, ir_->bool_type(),
                                    cas_marker, zero_v);

      spirv::Label winner_label = ir_->new_label();
      spirv::Label waiter_label = ir_->new_label();
      spirv::Label alloc_done_label = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, alloc_done_label,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, we_won, winner_label,
                     waiter_label);

      // ---- winner ----
      ir_->start_label(winner_label);
      auto wm_word_idx = ir_->uint_immediate_number(
          u32_t, contract.watermark_offset / 4u);
      auto wm_ptr =
          ir_->struct_array_access(u32_t, pool_meta_buffer, wm_word_idx);
      // Outputs of the winner block, joined into the alloc_done OpPhi:
      //   new_slot                  -- the slot value to publish
      //   winner_terminator_label   -- block whose terminator branches to
      //                                alloc_done (predecessor for OpPhi)
      // Both branches below (freelist-pop-then-bump vs direct bump) must
      // assign to these two variables before falling through.
      spirv::Value new_slot;
      spirv::Label winner_terminator_label;
      auto publish_pointer_slot = [&](spirv::Value slot) {
        auto slot_valid = ir_->make_value(
            spv::OpINotEqual, ir_->bool_type(), slot, zero_v);
        auto publish_label = ir_->new_label();
        auto overflow_label = ir_->new_label();
        auto after_publish = ir_->new_label();
        ir_->make_inst(spv::OpSelectionMerge, after_publish,
                       spv::SelectionControlMaskNone);
        ir_->make_inst(spv::OpBranchConditional, slot_valid, publish_label,
                       overflow_label);

        ir_->start_label(publish_label);
        auto publish_cell_stride_v =
            ir_->uint_immediate_number(u32_t, contract.cell_stride_bytes);
        auto publish_pool_offset_v =
            ir_->uint_immediate_number(u32_t, contract.pool_data_offset);
        auto publish_effective_slot =
            ir_->sub(slot, ir_->uint_immediate_number(u32_t, 1));
        auto publish_cell_offset = ir_->add(
            publish_pool_offset_v,
            ir_->mul(publish_effective_slot, publish_cell_stride_v));
        if (contract.cell_stride_bytes % 4 == 0) {
          zero_u32_region(pool_meta_buffer, publish_cell_offset,
                          contract.cell_stride_bytes,
                          "Vulkan pointer CAS-marker zero-init");
          hash_device_memory_barrier();
        }
        ir_->make_inst(spv::OpAtomicStore, slot_ptr,
                       /*scope=*/ir_->const_i32_one_,
                       /*semantics=*/ir_->const_i32_zero_, slot);
        ir_->make_inst(spv::OpBranch, after_publish);

        ir_->start_label(overflow_label);
        record_capacity_overflow(
            root_id, sn, SparseOverflowKind::Pointer,
            contract.pool_capacity);
        // Release waiters without publishing an out-of-range pool slot.
        ir_->make_inst(spv::OpAtomicStore, slot_ptr,
                       /*scope=*/ir_->const_i32_one_,
                       /*semantics=*/ir_->const_i32_zero_, zero_v);
        ir_->make_inst(spv::OpBranch, after_publish);
        ir_->start_label(after_publish);
        return after_publish;
      };
      if (contract.has_freelist) {
        // G1.b (2026-04-30 → B-2.a 2026-05): try to pop a recycled slot
        // off the freelist before bumping the watermark. The freelist is a
        // singly-linked stack rooted at freelist_head (offset known at
        // codegen time). Encoding: 0 = empty, otherwise (pool_index + 1)
        // — same as a slot value, so a successful pop yields a directly-
        // usable new_slot.
        //
        //   loop:
        //     head = atomicLoad(free_head)
        //     if head == 0: goto bump_path
        //     next = atomicLoad(freelist_links[head - 1])
        //     cas  = atomicCAS(free_head, head, next)
        //     if cas == head: new_slot_pop = head; goto publish_path
        //     // ABA-safe under our "no concurrent push+pop" constraint;
        //     // we just retry on contention from another popping thread.
        //
        // bump_path: same as the no-freelist code below — atomicIAdd
        // watermark and capacity-clamp. publish_path stores new_slot to
        // slot_ptr (this also releases waiters out of the spin loop).
        // Gating moved from `#if TI_VULKAN_POINTER_FREELIST` to runtime
        // `contract.has_freelist` (B-2.a); layout-side `#if` in
        // snode_struct_compiler still drives contract.has_freelist for
        // now, so behavior is byte-equivalent.
        auto fhead_word_idx = ir_->uint_immediate_number(
            u32_t, contract.freelist_head_offset / 4u);
        auto fhead_ptr =
            ir_->struct_array_access(u32_t, pool_meta_buffer, fhead_word_idx);
        auto flinks_word_base = ir_->uint_immediate_number(
            u32_t, contract.freelist_links_offset / 4u);

        spirv::Label fl_head_lbl = ir_->new_label();
        spirv::Label fl_body_lbl = ir_->new_label();
        spirv::Label fl_continue_lbl = ir_->new_label();
        spirv::Label fl_merge_lbl = ir_->new_label();
        spirv::Label bump_lbl = ir_->new_label();
        spirv::Label pop_lbl = ir_->new_label();
        spirv::Label publish_lbl = ir_->new_label();

        ir_->make_inst(spv::OpBranch, fl_head_lbl);

        // fl_head: load free_head, decide empty/non-empty.
        ir_->start_label(fl_head_lbl);
        auto fhead_cur =
            ir_->make_value(spv::OpAtomicLoad, u32_t, fhead_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics=*/ir_->const_i32_zero_);
        auto fhead_empty = ir_->make_value(spv::OpIEqual, ir_->bool_type(),
                                           fhead_cur, zero_v);
        // Both empty and successful-pop cases must leave through the loop's
        // declared merge before selecting the bump/publication path.
        ir_->make_inst(spv::OpLoopMerge, fl_merge_lbl, fl_continue_lbl,
                       spv::LoopControlMaskNone);
        ir_->make_inst(spv::OpBranchConditional, fhead_empty, fl_merge_lbl,
                       fl_body_lbl);

        // fl_body: try to CAS free_head from head to next.
        ir_->start_label(fl_body_lbl);
        auto fhead_node =
            ir_->sub(fhead_cur, ir_->uint_immediate_number(u32_t, 1));
        auto link_word_idx = ir_->add(flinks_word_base, fhead_node);
        auto link_ptr =
            ir_->struct_array_access(u32_t, pool_meta_buffer, link_word_idx);
        auto fhead_next =
            ir_->make_value(spv::OpAtomicLoad, u32_t, link_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics=*/ir_->const_i32_zero_);
        auto fhead_cas = ir_->make_value(
            spv::OpAtomicCompareExchange, u32_t, fhead_ptr,
            /*scope=*/ir_->const_i32_one_,
            /*semantics_eq=*/ir_->const_i32_zero_,
            /*semantics_uneq=*/ir_->const_i32_zero_, fhead_next, fhead_cur);
        auto fl_won = ir_->make_value(spv::OpIEqual, ir_->bool_type(),
                                      fhead_cas, fhead_cur);
        ir_->make_inst(spv::OpBranchConditional, fl_won, fl_merge_lbl,
                       fl_continue_lbl);

        // fl_continue: lost the head CAS to another popper, retry.
        ir_->start_label(fl_continue_lbl);
        ir_->make_inst(spv::OpBranch, fl_head_lbl);

        ir_->start_label(fl_merge_lbl);
        // Retain each lane's successful CAS result on loop exit.
        auto recycled = ir_->make_value(spv::OpPhi, u32_t, zero_v,
                                        fl_head_lbl, fhead_cas, fl_body_lbl);
        auto needs_bump = ir_->make_value(spv::OpIEqual, ir_->bool_type(),
                                          recycled, zero_v);
        ir_->make_inst(spv::OpSelectionMerge, publish_lbl,
                       spv::SelectionControlMaskNone);
        ir_->make_inst(spv::OpBranchConditional, needs_bump, bump_lbl, pop_lbl);

        // bump_path: freelist empty, fall back to watermark bump.
        ir_->start_label(bump_lbl);
        auto old_wm = ir_->make_value(spv::OpAtomicIAdd, u32_t, wm_ptr,
                                      /*scope=*/ir_->const_i32_one_,
                                      /*semantics=*/ir_->const_i32_zero_,
                                      ir_->uint_immediate_number(u32_t, 1));
        auto in_cap = ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                                      old_wm, cap_v);
        auto candidate =
            ir_->add(old_wm, ir_->uint_immediate_number(u32_t, 1));
        auto new_slot_bump = ir_->make_value(
            spv::OpSelect, u32_t, in_cap, candidate, zero_v);
        ir_->make_inst(spv::OpBranch, publish_lbl);

        ir_->start_label(pop_lbl);
        ir_->make_inst(spv::OpBranch, publish_lbl);

        // Publish either the bounded bump result or the recycled slot.
        ir_->start_label(publish_lbl);
        new_slot = ir_->make_value(spv::OpPhi, u32_t, new_slot_bump,
                                   bump_lbl, recycled, pop_lbl);
        winner_terminator_label = publish_pointer_slot(new_slot);
        ir_->make_inst(spv::OpBranch, alloc_done_label);
      } else {
        auto old_wm = ir_->make_value(spv::OpAtomicIAdd, u32_t, wm_ptr,
                                      /*scope=*/ir_->const_i32_one_,
                                      /*semantics=*/ir_->const_i32_zero_,
                                      ir_->uint_immediate_number(u32_t, 1));
        auto in_cap = ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                                      old_wm, cap_v);
        auto candidate =
            ir_->add(old_wm, ir_->uint_immediate_number(u32_t, 1));
        new_slot = ir_->make_value(spv::OpSelect, u32_t, in_cap, candidate,
                                   zero_v);
        winner_terminator_label = publish_pointer_slot(new_slot);
        ir_->make_inst(spv::OpBranch, alloc_done_label);
      }

      // ---- waiter ----
      // Either cas_marker == BUSY (someone resolving) or cas_marker >= 1
      // (someone already resolved). Either way, spin reads the slot
      // until it is non-BUSY; the spin's first iteration completes
      // immediately in the already-resolved case.
      ir_->start_label(waiter_label);
      spirv::Label spin_head = ir_->new_label();
      spirv::Label spin_continue = ir_->new_label();
      spirv::Label spin_merge = ir_->new_label();
      ir_->make_inst(spv::OpBranch, spin_head);

      ir_->start_label(spin_head);
      auto spin_cur =
          ir_->make_value(spv::OpAtomicLoad, u32_t, slot_ptr,
                          /*scope=*/ir_->const_i32_one_,
                          /*semantics=*/ir_->const_i32_zero_);
      auto spin_busy = ir_->make_value(spv::OpIEqual, ir_->bool_type(),
                                       spin_cur, busy_v);
      ir_->make_inst(spv::OpLoopMerge, spin_merge, spin_continue,
                     spv::LoopControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, spin_busy, spin_continue,
                     spin_merge);

      ir_->start_label(spin_continue);
      ir_->make_inst(spv::OpBranch, spin_head);

      ir_->start_label(spin_merge);
      // spin_cur is dominated here (defined in spin_head, single
      // predecessor of spin_merge).
      ir_->make_inst(spv::OpBranch, alloc_done_label);

      // ---- alloc_done: phi the winner's new_slot vs waiter's spin_cur ----
      ir_->start_label(alloc_done_label);
      final_slot = ir_->make_value(spv::OpPhi, u32_t, new_slot,
                                   winner_terminator_label, spin_cur,
                                   spin_merge);
      } else {  // contract.alloc_protocol == Legacy
      // ---- legacy atomicIAdd-first protocol (race-inflates watermark) ----
      // Read current slot non-atomically. The CAS below is the source of
      // truth for "who allocated"; a stale 0-read just sends us through
      // the allocate path where the CAS will tell us the real owner.
      auto cur_slot = ir_->load_variable(slot_ptr, u32_t);
      auto cond_zero = ir_->make_value(spv::OpIEqual, ir_->bool_type(),
                                       cur_slot,
                                       ir_->uint_immediate_number(u32_t, 0));

      spirv::Label alloc_label = ir_->new_label();
      spirv::Label use_label = ir_->new_label();
      spirv::Label merge_label = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, merge_label,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, cond_zero, alloc_label,
                     use_label);

      // alloc path
      ir_->start_label(alloc_label);
      auto wm_word_idx = ir_->uint_immediate_number(
          u32_t, contract.watermark_offset / 4u);
      auto wm_ptr =
          ir_->struct_array_access(u32_t, pool_meta_buffer, wm_word_idx);
      auto old_wm = ir_->make_value(spv::OpAtomicIAdd, u32_t, wm_ptr,
                                    /*scope=*/ir_->const_i32_one_,
                                    /*semantics=*/ir_->const_i32_zero_,
                                    ir_->uint_immediate_number(u32_t, 1));
      auto cap_v = ir_->uint_immediate_number(
          u32_t, contract.pool_capacity);
      auto in_cap = ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                                    old_wm, cap_v);
      auto new_slot = ir_->add(old_wm, ir_->uint_immediate_number(u32_t, 1));
      auto safe_new_slot = ir_->make_value(
          spv::OpSelect, u32_t, in_cap, new_slot,
          ir_->uint_immediate_number(u32_t, 0));
      auto cas_old = ir_->make_value(
          spv::OpAtomicCompareExchange, u32_t, slot_ptr,
          /*scope=*/ir_->const_i32_one_,
          /*semantics_eq=*/ir_->const_i32_zero_,
          /*semantics_uneq=*/ir_->const_i32_zero_, safe_new_slot,
          ir_->uint_immediate_number(u32_t, 0));
      auto we_won = ir_->make_value(spv::OpIEqual, ir_->bool_type(), cas_old,
                                    ir_->uint_immediate_number(u32_t, 0));
      auto claimed_slot = ir_->make_value(
          spv::OpSelect, u32_t, we_won, safe_new_slot, cas_old);
      auto alloc_slot = ir_->make_value(spv::OpSelect, u32_t, in_cap,
                                        claimed_slot, cas_old);
      auto overflow = ir_->make_value(spv::OpLogicalNot, ir_->bool_type(),
                                      in_cap);
      auto overflow_label = ir_->new_label();
      auto after_overflow_label = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_overflow_label,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, overflow, overflow_label,
                     after_overflow_label);
      ir_->start_label(overflow_label);
      record_capacity_overflow(
          root_id, sn, SparseOverflowKind::Pointer, contract.pool_capacity);
      ir_->make_inst(spv::OpBranch, after_overflow_label);
      ir_->start_label(after_overflow_label);
      ir_->make_inst(spv::OpBranch, merge_label);

      // use path
      ir_->start_label(use_label);
      ir_->make_inst(spv::OpBranch, merge_label);

      ir_->start_label(merge_label);
      final_slot =
          ir_->make_value(spv::OpPhi, u32_t, alloc_slot,
                          after_overflow_label, cur_slot, use_label);
      }
    } else {
      final_slot = ir_->load_variable(slot_ptr, u32_t);
    }

    if (sn->vulkan_runtime_block())
      return block_address(sn, final_slot);

    // effective_slot = (final_slot == 0) ? 0 : (final_slot - 1)
    auto is_zero = ir_->make_value(spv::OpIEqual, ir_->bool_type(), final_slot,
                                   ir_->uint_immediate_number(u32_t, 0));
    auto slot_minus_one =
        ir_->sub(final_slot, ir_->uint_immediate_number(u32_t, 1));
    auto effective_slot = ir_->make_value(
        spv::OpSelect, u32_t, is_zero,
        ir_->uint_immediate_number(u32_t, 0), slot_minus_one);

    auto cell_stride_v =
        ir_->uint_immediate_number(u32_t, contract.cell_stride_bytes);
    auto pool_offset_v = ir_->uint_immediate_number(
        u32_t, contract.pool_data_offset);
    spirv::Value cell_byte_offset;
    spirv::Value chunk_idx_val;  // C-2.5 §13.4: kept .id==0 (flat path);
                                 // see snode_struct_compiler.cpp comment.
    // C-2.5 §13.4 (2026-05-02): chunked allocator uses a single contiguous
    // pool buffer of full `capacity` cells with flat bump-style addressing
    // (byte-equivalent to AllocatorKind::Bump). The historical chunked
    // formula (chunk_idx = effective_slot >> chunk_log2; per_chunk_base ?
    // pool_data_offset : 0; cell_byte = per_chunk_base + local_slot *
    // cell_stride) emitted an `OpAccessChain` indexing into a per-binding
    // `OpTypeArray<SSBO,max_chunks>` with a runtime `chunk_idx`, which
    // requires `SPV_EXT_descriptor_indexing` + `NonUniform` decoration;
    // without those the Vulkan spec leaves the behavior undefined and
    // tested drivers silently collapse all accesses to chunk[0]. The
    // eager allocation of all extra chunks at construction time already
    // negated the design's only benefit (lazy growth), so flattening here
    // is both correct and simpler. AllocatorKind::Chunked is retained on
    // the contract for forward compatibility with a future true
    // lazy-growth path.
    cell_byte_offset = ir_->add(
        pool_offset_v, ir_->mul(effective_slot, cell_stride_v));
    // G10-P2 (2026-04-30 → B-2.a 2026-05): for inactive reads
    // (do_activate=false), route the byte offset to the per-pointer-SNode
    // ambient zone instead of pool[0]. The ambient zone is cell_stride
    // bytes of zero-initialized memory at contract.ambient_offset. Inactive
    // reads match LLVM's ambient_val_addr semantics. Overflowing activation
    // also routes its failed write to this safe cell until the synchronization
    // boundary reports the recorded capacity error.
    // Gating moved from compile-time `#if TI_VULKAN_POINTER_AMBIENT_ZONE`
    // to runtime `contract.has_ambient_zone` (B-2.a). Layout is still
    // gated by the same compile-time macro in snode_struct_compiler, so
    // contract.has_ambient_zone == (macro defined) at this stage; B-2.b
    // will make the gate fully runtime via CompileConfig.
    if (contract.has_ambient_zone) {
      auto ambient_offset_v = ir_->uint_immediate_number(
          u32_t, contract.ambient_offset);
      cell_byte_offset = ir_->make_value(
          spv::OpSelect, u32_t, is_zero, ambient_offset_v, cell_byte_offset);
      // C-2.5: ambient zone lives in chunk[0]; force chunk_idx=0 when
      // routing to it so struct_array_access_chunked picks the right
      // descriptor-array slot.
      if (contract.allocator_kind ==
              SpirvAllocatorContract::AllocatorKind::Chunked &&
          chunk_idx_val.id != 0) {
        auto zero_v = ir_->uint_immediate_number(u32_t, 0);
        chunk_idx_val = ir_->make_value(
            spv::OpSelect, u32_t, is_zero, zero_v, chunk_idx_val);
      }
    }
    if (chunk_idx_out != nullptr) {
      *chunk_idx_out = chunk_idx_val;
    }
    return cell_byte_offset;
  }

  // SNodeOpType::is_active has type u1. Keep the query boolean until use.
  spirv::Value pointer_is_active(spirv::Value parent_byte_offset,
                                 int root_id,
                                 const SNode *sn,
                                 spirv::Value index_u32) {
    mark_buffer_access(container_buffer_info(sn, root_id),
               BufferBind::kAccessRead);
    auto u32_t = ir_->u32_type();
    // B-3.c-2: parent's container buffer; OFF default = root.
    auto root_buffer = container_buffer_value(sn, root_id);
    auto idx_u32 = ir_->cast(u32_t, index_u32);
    auto slot_ptr =
        pointer_slot_ptr(root_buffer, parent_byte_offset, idx_u32);
    auto slot_value = ir_->load_variable(slot_ptr, u32_t);
    return ir_->make_value(spv::OpUGreaterThan, ir_->bool_type(), slot_value,
                           ir_->uint_immediate_number(u32_t, 0));
  }

  // deactivate: write 0 to slot. The pool entry is leaked until clear_all.
  void pointer_deactivate(spirv::Value parent_byte_offset,
                          int root_id,
                          const SNode *sn,
                          spirv::Value index_u32) {
    // 路线 B B-1：见 pointer_lookup_or_activate 同名注释。
    const auto &contract =
        compiled_structs_[root_id].pointer_contracts.at(sn->id);
    mark_buffer_access(container_buffer_info(sn, root_id),
               BufferBind::kAccessReadWrite);
    if (contract.pool_buffer_binding_id >= 0) {
      mark_buffer_access(BufferInfo(BufferType::NodeAllocatorPool,
                    contract.pool_buffer_binding_id),
               BufferBind::kAccessReadWrite);
    }
    auto u32_t = ir_->u32_type();
    // B-3.c-2: parent's container buffer; OFF default = root.
    auto root_buffer = container_buffer_value(sn, root_id);
    // B-3.c-1/c-2：sn 自身池的元数据 (freelist) 在 ON 时走 sn 自己的
    // NodeAllocatorPool buffer；slot_ptr 走 parent 的容器 buffer。
    auto pool_meta_buffer =
        contract.pool_buffer_binding_id >= 0
            ? get_buffer_value(
                  BufferInfo(BufferType::NodeAllocatorPool,
                             contract.pool_buffer_binding_id),
                  PrimitiveType::u32)
            : root_buffer;
    auto idx_u32 = ir_->cast(u32_t, index_u32);
    auto slot_ptr =
        pointer_slot_ptr(root_buffer, parent_byte_offset, idx_u32);
    if (contract.deterministic_slot) {
      auto zero_v = ir_->uint_immediate_number(u32_t, 0);
      auto old_slot = ir_->make_value(
          spv::OpAtomicExchange, u32_t, slot_ptr,
          /*scope=*/ir_->const_i32_one_,
          /*semantics=*/ir_->const_i32_zero_, zero_v);
      auto was_active = ir_->make_value(spv::OpINotEqual, ir_->bool_type(),
                                        old_slot, zero_v);

      spirv::Label clear_label = ir_->new_label();
      spirv::Label done_label = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, done_label,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, was_active, clear_label,
                     done_label);

      ir_->start_label(clear_label);
      if (sn->vulkan_runtime_block()) {
        zero_block(pool_meta_buffer, block_address(sn, old_slot),
                   layout_word(sn, grid_layout(sn).blocks.front().stride));
        hash_device_memory_barrier();
      } else if (contract.cell_stride_bytes % 4 == 0) {
        auto cell_stride_v =
            ir_->uint_immediate_number(u32_t, contract.cell_stride_bytes);
        auto pool_offset_v =
            ir_->uint_immediate_number(u32_t, contract.pool_data_offset);
        auto effective_slot =
            ir_->sub(old_slot, ir_->uint_immediate_number(u32_t, 1));
        auto cell_offset =
            ir_->add(pool_offset_v, ir_->mul(effective_slot, cell_stride_v));
        // Inline small cells. A fully unrolled 32 x 32 i32 bitmasked
        // block would otherwise emit 1,056 stores in this shader.
        constexpr uint32_t kMaxInlineWords = 16;
        if (contract.cell_stride_bytes > kMaxInlineWords * sizeof(uint32_t)) {
          zero_block(pool_meta_buffer, cell_offset, cell_stride_v);
        } else {
          zero_u32_region(pool_meta_buffer, cell_offset,
                          contract.cell_stride_bytes,
                          "Vulkan pointer deterministic-slot deactivate clear");
        }
        hash_device_memory_barrier();
      }
      ir_->make_inst(spv::OpBranch, done_label);
      ir_->start_label(done_label);
      return;
    }
    if (contract.has_freelist) {
      // G1.b (2026-04-30 → B-2.a 2026-05): push the slot onto the freelist
      // before clearing it, so a later activate can recycle the pool cell
      // instead of consuming a fresh watermark slot. The freelist is a
      // singly-linked stack rooted at freelist_head; both head and
      // freelist_links[i] use slot-value encoding (0 = empty/tail,
      // otherwise pool_index+1).
      //
      //   old_slot = atomicExchange(slot, 0)
      //   if old_slot != 0 and old_slot != BUSY:
      //     loop:
      //       head = atomicLoad(free_head)
      //       atomicStore(freelist_links[old_slot - 1], head)
      //       cas  = atomicCAS(free_head, head, old_slot)
      //       if cas == head: done
      //
      // Constraints (documented in §4.6.4):
      //   - deactivate and activate MUST NOT race on the same root buffer
      //     within a single dispatch (ABA on free_head is unprotected).
      //   - BUSY (0xFFFFFFFFu) means another invocation is mid-allocation;
      //     we leave it alone (do not exchange to 0) and skip the push, so
      //     that activate's spin loop converges normally.
      //
      // SPIR-V structured-control-flow note: the outer Selection (skip if
      // 0/BUSY) and the inner Loop must use DISTINCT merge blocks. We use
      // deact_done_lbl as the Selection merge and loop_done_lbl as the
      // Loop merge; loop_done_lbl branches into deact_done_lbl. Gating
      // moved from `#if TI_VULKAN_POINTER_FREELIST` to runtime
      // `contract.has_freelist` (B-2.a).
      auto zero_v = ir_->uint_immediate_number(u32_t, 0);
      auto busy_v = ir_->uint_immediate_number(u32_t, 0xFFFFFFFFu);
      auto fhead_word_idx = ir_->uint_immediate_number(
          u32_t, contract.freelist_head_offset / 4u);
      auto fhead_ptr =
          ir_->struct_array_access(u32_t, pool_meta_buffer, fhead_word_idx);
      auto flinks_word_base = ir_->uint_immediate_number(
          u32_t, contract.freelist_links_offset / 4u);

      // Atomically claim and clear the slot.
      auto old_slot = ir_->make_value(
          spv::OpAtomicExchange, u32_t, slot_ptr,
          /*scope=*/ir_->const_i32_one_,
          /*semantics=*/ir_->const_i32_zero_, zero_v);
      auto re_zero = ir_->make_value(spv::OpIEqual, ir_->bool_type(),
                                     old_slot, zero_v);
      auto re_busy = ir_->make_value(spv::OpIEqual, ir_->bool_type(),
                                     old_slot, busy_v);
      auto re_skip = ir_->make_value(spv::OpLogicalOr, ir_->bool_type(),
                                     re_zero, re_busy);

      spirv::Label push_loop_head = ir_->new_label();
      spirv::Label push_loop_body = ir_->new_label();
      spirv::Label push_loop_continue = ir_->new_label();
      spirv::Label loop_done_lbl = ir_->new_label();
      spirv::Label deact_done_lbl = ir_->new_label();

      ir_->make_inst(spv::OpSelectionMerge, deact_done_lbl,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, re_skip, deact_done_lbl,
                     push_loop_head);

      // push loop: CAS free_head from head to old_slot until success.
      ir_->start_label(push_loop_head);
      auto head_cur =
          ir_->make_value(spv::OpAtomicLoad, u32_t, fhead_ptr,
                          /*scope=*/ir_->const_i32_one_,
                          /*semantics=*/ir_->const_i32_zero_);
      ir_->make_inst(spv::OpLoopMerge, loop_done_lbl, push_loop_continue,
                     spv::LoopControlMaskNone);
      ir_->make_inst(spv::OpBranch, push_loop_body);

      ir_->start_label(push_loop_body);
      auto old_node =
          ir_->sub(old_slot, ir_->uint_immediate_number(u32_t, 1));
      auto link_word_idx = ir_->add(flinks_word_base, old_node);
      auto link_ptr =
          ir_->struct_array_access(u32_t, pool_meta_buffer, link_word_idx);
      // Stage links[old_node] = head before the CAS publishes the new head.
      ir_->make_inst(spv::OpAtomicStore, link_ptr,
                     /*scope=*/ir_->const_i32_one_,
                     /*semantics=*/ir_->const_i32_zero_, head_cur);
      auto head_cas = ir_->make_value(
          spv::OpAtomicCompareExchange, u32_t, fhead_ptr,
          /*scope=*/ir_->const_i32_one_,
          /*semantics_eq=*/ir_->const_i32_zero_,
          /*semantics_uneq=*/ir_->const_i32_zero_, old_slot, head_cur);
      auto pushed = ir_->make_value(spv::OpIEqual, ir_->bool_type(), head_cas,
                                    head_cur);
      ir_->make_inst(spv::OpBranchConditional, pushed, loop_done_lbl,
                     push_loop_continue);

      ir_->start_label(push_loop_continue);
      ir_->make_inst(spv::OpBranch, push_loop_head);

      ir_->start_label(loop_done_lbl);
      ir_->make_inst(spv::OpBranch, deact_done_lbl);

      ir_->start_label(deact_done_lbl);
    } else {
      ir_->store_variable(slot_ptr, ir_->uint_immediate_number(u32_t, 0));
    }
  }

  static SparseGridLayout grid_layout(const SNode *grid) {
    SparseGridLayout layout(grid->vulkan_runtime_axes);
    auto *block = grid->vulkan_runtime_block();
    while (block) {
      layout.append(block->vulkan_runtime_axes);
      block = block->ch.size() == 1 && block->ch.front()->type == SNodeType::bitmasked
                  ? block->ch.front().get()
                  : nullptr;
    }
    return layout;
  }

  static const SNode *block_grid(const SNode *block) {
    while (block->type == SNodeType::bitmasked)
      block = block->parent;
    return block;
  }

  spirv::Value layout_word(const SNode *grid, uint32_t from_end) {
    const auto root_id = snode_to_root_.at(grid->id);
    auto root = get_buffer_value(BufferInfo(BufferType::Root, root_id),
                                 PrimitiveType::u32);
    return ir_->grid_layout_word(root, from_end);
  }

  spirv::Value grid_extent(const SNode *node, int axis) {
    TI_ASSERT(axis >= 0 && axis < taichi_max_num_indices);
    if (!(node->vulkan_runtime_axes & (1u << axis)))
      return ir_->uint_immediate_number(ir_->u32_type(), node->extractors[axis].shape);
    if (node->type == SNodeType::bitmasked) {
      const auto *grid = block_grid(node);
      return layout_word(grid, grid_layout(grid).blocks.at(node->depth - 2).axis(axis));
    }
    TI_ASSERT(axis > 0);
    return layout_word(node, grid_layout(node).pointer_axis(axis));
  }

  spirv::Value block_cells(const SNode *node) {
    if (!node->vulkan_runtime_axes)
      return make_pointer(node->num_cells_per_container);
    const auto *grid = block_grid(node);
    return layout_word(grid, grid_layout(grid).blocks.at(node->depth - 2).cells());
  }

  static bool has_block_stride(const SNode *node) {
    return node->type == SNodeType::bitmasked && node->ch.size() == 1 &&
           node->ch.front()->type == SNodeType::bitmasked &&
           block_grid(node)->vulkan_runtime_block();
  }

  // At every non-leaf level a cell is exactly one child container.
  spirv::Value cell_stride(const SNodeDescriptor &desc) {
    const auto *node = desc.snode;
    if (has_block_stride(node)) {
      const auto *grid = block_grid(node);
      return layout_word(grid, grid_layout(grid).blocks.at(node->depth - 1).stride);
    }
    return make_pointer(desc.cell_stride);
  }

  spirv::Value mask_offset(const SNodeDescriptor &desc) {
    const auto *node = desc.snode;
    if (node->vulkan_runtime_axes || has_block_stride(node))
      return ir_->mul(cell_stride(desc), block_cells(node));
    return make_pointer(desc.cell_stride * node->num_cells_per_container);
  }

  // Slot zero names the ambient block. The first live slot immediately
  // follows it, so every slot uses the same address calculation.
  spirv::Value block_address(const SNode *grid, spirv::Value slot) {
    auto stride = layout_word(grid, grid_layout(grid).blocks.front().stride);
    const auto &contract =
        compiled_structs_[snode_to_root_.at(grid->id)].pointer_contracts.at(grid->id);
    return ir_->add(make_pointer(contract.ambient_offset), ir_->mul(slot, stride));
  }

  spirv::Value axis_coordinate(const SNode *node, int axis, spirv::Value flat) {
    const auto u32 = ir_->u32_type();
    auto varies = [&](int k) {
      return (node->vulkan_runtime_axes & (1u << k)) || node->extractors[k].shape > 1;
    };
    if (!varies(axis))
      return ir_->uint_immediate_number(u32, 0);
    for (int k = taichi_max_num_indices - 1; k > axis; --k) {
      if (varies(k))
        flat = ir_->make_value(spv::OpUDiv, u32, flat, grid_extent(node, k));
    }
    if (axis > 0)
      flat = ir_->make_value(spv::OpUMod, u32, flat, grid_extent(node, axis));
    return flat;
  }

  // The active list stores the scan index directly: pointer slot followed
  // by local block indices. Decode only the coordinates the loop uses.
  spirv::Value grid_coordinate(const SNode *grid,
                               const SNode *node,
                               int axis,
                               spirv::Value flat) {
    const auto u32 = ir_->u32_type();
    auto imm = [&](uint32_t n) { return ir_->uint_immediate_number(u32, n); };
    if (node != grid && grid->vulkan_runtime_block()) {
      const auto count = block_cells(node);
      const auto outer = ir_->make_value(spv::OpUDiv, u32, flat, count);
      const auto inner = ir_->make_value(spv::OpUMod, u32, flat, count);
      const auto parent = grid_coordinate(grid, node->parent, axis, outer);
      return ir_->add(ir_->mul(parent, grid_extent(node, axis)),
                      axis_coordinate(node, axis, inner));
    }
    spirv::Value offset;
    uint32_t scale = 1;
    for (; node != grid; node = node->parent) {
      const auto &e = node->extractors[axis];
      if (e.active && e.shape > 1) {
        auto local = flat;
        if (e.acc_shape > 1)
          local = ir_->make_value(spv::OpUDiv, u32, flat, imm(e.acc_shape));
        local = ir_->make_value(spv::OpUMod, u32, local, imm(e.shape));
        offset = scale == 1 ? local : ir_->add(offset, ir_->mul(local, imm(scale)));
        scale *= e.shape;
      }
      if (node->num_cells_per_container > 1)
        flat = ir_->make_value(spv::OpUDiv, u32, flat,
                               imm(node->num_cells_per_container));
    }
    flat = axis_coordinate(grid, axis, flat);
    return scale == 1 ? flat : ir_->add(ir_->mul(flat, imm(scale)), offset);
  }

  void visit(SNodeOpStmt *stmt) override {
    if (stmt->op_type == SNodeOpType::length && stmt->snode->vulkan_runtime_axes) {
      const int axis = stmt->val->as<ConstStmt>()->val.val_i32;
      ir_->register_value(stmt->raw_name(),
                          ir_->cast(ir_->i32_type(), grid_extent(stmt->snode, axis)));
      return;
    }
    const int root_id = snode_to_root_.at(stmt->snode->id);
    std::string parent = stmt->ptr->raw_name();
    spirv::Value parent_val = ir_->query_value(parent);

    if (stmt->snode->type == SNodeType::bitmasked) {
      spirv::Value input_index_val =
          ir_->cast(parent_val.stype, ir_->query_value(stmt->val->raw_name()));

      if (stmt->op_type == SNodeOpType::is_active) {
        auto is_active =
            bitmasked_activation(ActivationOp::query, parent_val, root_id,
                                 stmt->snode, input_index_val);
        ir_->register_value(stmt->raw_name(), is_active);
      } else if (stmt->op_type == SNodeOpType::deactivate) {
        spirv::Value prev_word = bitmasked_activation(
            ActivationOp::deactivate, parent_val, root_id, stmt->snode,
            input_index_val);
        if (bitmasked_clear_data_on_deactivate_) {
          // G11-A: emit "if I am the unique 1->0 flipper, memset cell=0".
          // OpAtomicAnd 返回 pre-AND 旧 word；旧 word 中我的 bit==1 即唯一
          // 翻位者。memset 序列对外部读者无可见 race：mask 翻 0 后
          // is_active=false，runtime 路径不再 sample 该 cell。
          auto u32_t = ir_->u32_type();
          auto idx_u32 = ir_->cast(u32_t, input_index_val);
          auto bit_idx =
              ir_->make_value(spv::OpBitwiseAnd, u32_t, idx_u32,
                              ir_->uint_immediate_number(u32_t, 31));
          auto bit_mask = ir_->make_value(
              spv::OpShiftLeftLogical, u32_t,
              ir_->uint_immediate_number(u32_t, 1), bit_idx);
          auto and_v =
              ir_->make_value(spv::OpBitwiseAnd, u32_t, prev_word, bit_mask);
          auto was_active =
              ir_->ne(and_v, ir_->uint_immediate_number(u32_t, 0));

          spirv::Label clear_lbl = ir_->new_label();
          spirv::Label merge_lbl = ir_->new_label();
          ir_->make_inst(spv::OpSelectionMerge, merge_lbl,
                         spv::SelectionControlMaskNone);
          ir_->make_inst(spv::OpBranchConditional, was_active, clear_lbl,
                         merge_lbl);
          ir_->start_label(clear_lbl);

          const auto &snode_descs =
              compiled_structs_[root_id].snode_descriptors;
          const auto &desc = snode_descs.at(stmt->snode->id);
          auto buffer = container_buffer_value(stmt->snode, root_id);
          auto stride = cell_stride(desc);
          auto offset = ir_->add(parent_val, ir_->mul(idx_u32, stride));
          if (has_block_stride(stmt->snode)) {
            zero_block(buffer, offset, stride);
          } else {
            zero_u32_region(buffer, offset, static_cast<uint32_t>(desc.cell_stride),
                            "Vulkan bitmasked deactivate clear");
          }
          ir_->make_inst(spv::OpBranch, merge_lbl);
          ir_->start_label(merge_lbl);
        }
      } else if (stmt->op_type == SNodeOpType::activate) {
        bitmasked_activation(ActivationOp::activate, parent_val, root_id,
                             stmt->snode, input_index_val);
      } else {
        TI_NOT_IMPLEMENTED;
      }
    } else if (stmt->snode->type == SNodeType::pointer) {
      // Phase 2b: pointer SNode ops on Vulkan. Pool-backed bump allocator.
      spirv::Value input_index_val = ir_->query_value(stmt->val->raw_name());

      if (stmt->op_type == SNodeOpType::is_active) {
        auto is_active = pointer_is_active(parent_val, root_id, stmt->snode,
                                           input_index_val);
        ir_->register_value(stmt->raw_name(), is_active);
      } else if (stmt->op_type == SNodeOpType::deactivate) {
        pointer_deactivate(parent_val, root_id, stmt->snode, input_index_val);
      } else if (stmt->op_type == SNodeOpType::activate) {
        // Discard the address result; activate is a side-effecting op.
        (void)pointer_lookup_or_activate(parent_val, root_id, stmt->snode,
                                         input_index_val,
                                         /*do_activate=*/true);
      } else {
        TI_NOT_IMPLEMENTED;
      }
    } else if (stmt->snode->type == SNodeType::hash) {
      spirv::Value input_index_val = ir_->query_value(stmt->val->raw_name());

      if (stmt->op_type == SNodeOpType::is_active) {
        auto is_active =
            hash_is_active(parent_val, root_id, stmt->snode, input_index_val);
        ir_->register_value(stmt->raw_name(), is_active);
      } else if (stmt->op_type == SNodeOpType::deactivate) {
        hash_deactivate(parent_val, root_id, stmt->snode, input_index_val);
      } else if (stmt->op_type == SNodeOpType::activate) {
        (void)hash_lookup_or_activate(parent_val, root_id, stmt->snode,
                                      input_index_val,
                                      /*do_activate=*/true);
      } else {
        TI_NOT_IMPLEMENTED;
      }
    } else if (stmt->snode->type == SNodeType::dynamic) {
#if defined(TI_VULKAN_DYNAMIC)
      mark_buffer_access(container_buffer_info(stmt->snode, root_id),
             (stmt->op_type == SNodeOpType::length ||
              stmt->op_type == SNodeOpType::is_active)
                 ? BufferBind::kAccessRead
                 : BufferBind::kAccessReadWrite);
      // G4: dynamic SNode on Vulkan via flat layout + length suffix.
      //   container = [data: cell_stride * N][length u32]
      // length is zero-initialized by root buffer memset. activate uses
      // OpAtomicUMax(length, idx+1); allocate uses OpAtomicIAdd(length,1);
      // is_active reads length and compares idx < length; deactivate stores
      // 0 to length. The cell address for a given index i is
      //   parent_byte_offset + i * cell_stride
      // matching the flat container layout (no chunk indirection).
      const auto &snode_descs = compiled_structs_[root_id].snode_descriptors;
      const auto &desc = snode_descs.at(stmt->snode->id);
      auto u32_t = ir_->u32_type();
      // B-3.c-2: dynamic 容器（含 length 后缀）位于 parent's container buffer。
      auto root_buffer = container_buffer_value(stmt->snode, root_id);
      auto len_ptr = dynamic_length_ptr(root_buffer, parent_val, desc);

      if (stmt->op_type == SNodeOpType::length) {
        auto len_val = ir_->make_value(
            spv::OpAtomicLoad, u32_t, len_ptr,
            /*scope=*/ir_->const_i32_one_,
            /*semantics=*/ir_->const_i32_zero_);
        auto ret =
            ir_->cast(ir_->get_primitive_type(stmt->ret_type), len_val);
        ir_->register_value(stmt->raw_name(), ret);
      } else if (stmt->op_type == SNodeOpType::deactivate) {
        ir_->make_inst(spv::OpAtomicStore, len_ptr,
                       /*scope=*/ir_->const_i32_one_,
                       /*semantics=*/ir_->const_i32_zero_,
                       ir_->uint_immediate_number(u32_t, 0));
        dynamic_zero_all_cells(root_buffer, parent_val, desc);
        hash_device_memory_barrier();
      } else if (stmt->op_type == SNodeOpType::is_active) {
        auto idx =
            ir_->cast(u32_t, ir_->query_value(stmt->val->raw_name()));
        auto len_val = ir_->make_value(
            spv::OpAtomicLoad, u32_t, len_ptr,
            /*scope=*/ir_->const_i32_one_,
            /*semantics=*/ir_->const_i32_zero_);
        auto active = ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                                      idx, len_val);
        ir_->register_value(stmt->raw_name(), active);
      } else if (stmt->op_type == SNodeOpType::activate) {
        auto idx =
            ir_->cast(u32_t, ir_->query_value(stmt->val->raw_name()));
        dynamic_activate_cells(root_buffer, parent_val, root_id, stmt->snode,
                               desc, len_ptr, idx);
      } else if (stmt->op_type == SNodeOpType::allocate) {
        // ti.append: i = atomicAdd(length, 1); store i to alloca; the
        // resulting cell address is parent_val + i * cell_stride.
        auto idx = ir_->make_value(
            spv::OpAtomicIAdd, u32_t, len_ptr,
            /*scope=*/ir_->const_i32_one_,
            /*semantics=*/ir_->const_i32_zero_,
            ir_->uint_immediate_number(u32_t, 1));
        const uint32_t capacity = static_cast<uint32_t>(
            stmt->snode->num_cells_per_container);
        auto cap = ir_->uint_immediate_number(u32_t, capacity);
        auto in_range =
            ir_->make_value(spv::OpULessThan, ir_->bool_type(), idx, cap);
        auto append_label = ir_->new_label();
        auto overflow_label = ir_->new_label();
        auto after_append = ir_->new_label();
        ir_->make_inst(spv::OpSelectionMerge, after_append,
                       spv::SelectionControlMaskNone);
        ir_->make_inst(spv::OpBranchConditional, in_range, append_label,
                       overflow_label);
        ir_->start_label(append_label);
        dynamic_zero_cell(root_buffer, parent_val, desc, idx);
        hash_device_memory_barrier();
        ir_->make_inst(spv::OpBranch, after_append);
        ir_->start_label(overflow_label);
        (void)ir_->make_value(spv::OpAtomicUMin, u32_t, len_ptr,
                              /*scope=*/ir_->const_i32_one_,
                              /*semantics=*/ir_->const_i32_zero_, cap);
        record_capacity_overflow(
            root_id, stmt->snode, SparseOverflowKind::Dynamic, capacity);
        ir_->make_inst(spv::OpBranch, after_append);
        ir_->start_label(after_append);
        auto safe_idx = ir_->make_value(
            spv::OpSelect, u32_t, in_range, idx,
            ir_->uint_immediate_number(u32_t, 0));
        auto alloca_ptr = ir_->query_value(stmt->val->raw_name());
        auto idx_i32 = ir_->cast(ir_->i32_type(), safe_idx);
        ir_->store_variable(alloca_ptr, idx_i32);
        auto cell_addr =
            dynamic_cell_byte_offset(parent_val, desc, safe_idx);
        ir_->register_value(stmt->raw_name(), cell_addr);
      } else {
        TI_NOT_IMPLEMENTED;
      }
#else
      TI_NOT_IMPLEMENTED;
#endif
    } else {
      TI_NOT_IMPLEMENTED;
    }
  }

  void visit(SNodeLookupStmt *stmt) override {
    // TODO: SNodeLookupStmt -> GetSNodeCellStmt ?
    bool is_root{false};  // Eliminate first root snode access
    const int root_id = snode_to_root_.at(stmt->snode->id);
    std::string parent;

    if (stmt->input_snode) {
      parent = stmt->input_snode->raw_name();
    } else {
      TI_ASSERT(root_stmts_.at(root_id) != nullptr);
      parent = root_stmts_.at(root_id)->raw_name();
    }
    const auto *sn = stmt->snode;

    spirv::Value parent_val = ir_->query_value(parent);

    if (stmt->activate) {
      if (sn->type == SNodeType::dense) {
        // Do nothing
      } else if (sn->type == SNodeType::bitmasked) {
        spirv::Value input_index_val =
            ir_->query_value(stmt->input_index->raw_name());
        bitmasked_activation(ActivationOp::activate, parent_val, root_id, sn,
                             input_index_val);
      } else if (sn->type == SNodeType::pointer) {
        // Pointer activation is folded into the lookup below: when activate
        // is requested we run pointer_lookup_or_activate(do_activate=true)
        // which both allocates (if needed) and produces the cell address.
      } else if (sn->type == SNodeType::hash) {
        // Hash activation is folded into the lookup below for the same reason:
        // the probe either finds the existing bucket or claims one and returns
        // the payload address.
      } else if (sn->type == SNodeType::dynamic) {
#if defined(TI_VULKAN_DYNAMIC)
        mark_buffer_access(container_buffer_info(sn, root_id),
                           BufferBind::kAccessReadWrite);
        const auto &snode_descs = compiled_structs_[root_id].snode_descriptors;
        const auto &desc = snode_descs.at(sn->id);
        auto u32_t = ir_->u32_type();
        auto dyn_buffer = container_buffer_value(sn, root_id);
        auto input_index_val = ir_->cast(
            u32_t, ir_->query_value(stmt->input_index->raw_name()));
        auto len_ptr = dynamic_length_ptr(dyn_buffer, parent_val, desc);
        dynamic_activate_cells(dyn_buffer, parent_val, root_id, sn, desc,
                               len_ptr, input_index_val);
#else
        TI_NOT_IMPLEMENTED;
#endif
      } else {
        TI_NOT_IMPLEMENTED;
      }
    }

    spirv::Value val;
    if (is_root) {
      val = parent_val;  // Assert Root[0] access at first time
    } else if (sn->type == SNodeType::pointer) {
      // Phase 2b: pointer indirection -> pool cell byte offset.
      spirv::Value input_index_val =
          ir_->query_value(stmt->input_index->raw_name());
      // C-2.5 (2026-05): capture chunk_idx for chunked allocators so the
      // leaf at_buffer() can route via struct_array_access_chunked. For
      // non-chunked pools chunk_idx_val.id == 0 (default) and no
      // ptr_to_chunk_idx_ entry is recorded, byte-equivalent path.
      spirv::Value chunk_idx_val;
      val = pointer_lookup_or_activate(parent_val, root_id, sn, input_index_val,
                                       /*do_activate=*/stmt->activate,
                                       &chunk_idx_val);
      if (chunk_idx_val.id != 0) {
        ptr_to_chunk_idx_[stmt] = chunk_idx_val;
      }
    } else if (sn->type == SNodeType::hash) {
      spirv::Value input_index_val =
          ir_->query_value(stmt->input_index->raw_name());
      val = hash_lookup_or_activate(parent_val, root_id, sn, input_index_val,
                                    /*do_activate=*/stmt->activate);
    } else if (sn->type == SNodeType::dynamic) {
      const auto &desc =
          compiled_structs_[root_id].snode_descriptors.at(sn->id);
      auto u32_t = ir_->u32_type();
      auto input_index_val = ir_->cast(
          u32_t, ir_->query_value(stmt->input_index->raw_name()));
      auto cap = ir_->uint_immediate_number(
          u32_t, static_cast<uint32_t>(sn->num_cells_per_container));
      auto in_range = ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                                      input_index_val, cap);
      auto safe_index = stmt->activate
                            ? ir_->make_value(
                                  spv::OpSelect, u32_t, in_range,
                                  input_index_val,
                                  ir_->uint_immediate_number(u32_t, 0))
                            : input_index_val;
      val = dynamic_cell_byte_offset(parent_val, desc, safe_index);
    } else if (sn->type == SNodeType::quant_array) {
      // G9.2 (2026-04-30): all user cells in a quant_array share ONE
      // physical word inside the parent cell, so the byte address does
      // NOT advance with input_index.  Instead, we record an SSA bit
      // offset of `element_num_bits * input_index` on the side table;
      // GlobalLoadStmt / GlobalStoreStmt below will combine it with the
      // physical word load.  Mirrors codegen_llvm.cpp::create_bit_ptr.
      auto *qat = sn->dt->as<QuantArrayType>();
      const int element_num_bits = qat->get_element_num_bits();
      spirv::Value input_index_val = ir_->cast(
          ir_->u32_type(), ir_->query_value(stmt->input_index->raw_name()));
      spirv::Value bit_off = ir_->mul(
          input_index_val,
          ir_->uint_immediate_number(ir_->u32_type(),
                                     static_cast<uint32_t>(element_num_bits)));
      val = parent_val;  // byte address unchanged
      bit_ptr_bit_offsets_[stmt] = bit_off;
    } else if (sn->type == SNodeType::bit_struct) {
      // G9.3b (2026-05-01): bit_struct has no axes -- the lookup just
      // forwards the parent's byte address (the dense->bit_struct
      // GetChStmt result).  Mirrors codegen_llvm.cpp where
      // `llvm_val[stmt] = parent`.  The per-member bit offset is added
      // later by GetChStmt(bit_struct -> place).
      val = parent_val;
      // Forward the parent's buffer mapping so at_buffer() works on the
      // BitStructStoreStmt's `ptr` (which may be this lookup stmt).
      auto it = ptr_to_buffers_.find(stmt->input_snode);
      if (it != ptr_to_buffers_.end()) {
        ptr_to_buffers_[stmt] = it->second;
      }
      // C-2.5: forward chunk_idx through bit_struct lookup.
      auto cit = ptr_to_chunk_idx_.find(stmt->input_snode);
      if (cit != ptr_to_chunk_idx_.end()) {
        ptr_to_chunk_idx_[stmt] = cit->second;
      }
    } else {
      const auto &snode_descs = compiled_structs_[root_id].snode_descriptors;
      const auto &desc = snode_descs.at(sn->id);

      spirv::Value input_index_val = ir_->cast(
          parent_val.stype, ir_->query_value(stmt->input_index->raw_name()));
      spirv::Value stride = cell_stride(desc);
      spirv::Value offset = ir_->mul(input_index_val, stride);
      val = ir_->add(parent_val, offset);
      // C-2.5: forward chunk_idx from parent (dense lookup advances byte
      // address within the same cell of the same chunk).
      auto cit = ptr_to_chunk_idx_.find(stmt->input_snode);
      if (cit != ptr_to_chunk_idx_.end()) {
        ptr_to_chunk_idx_[stmt] = cit->second;
      }
    }
    ir_->register_value(stmt->raw_name(), val);
  }

  void visit(RandStmt *stmt) override {
    spirv::Value val;
    mark_buffer_access(BufferType::GlobalTmps, BufferBind::kAccessReadWrite);
    spirv::Value global_tmp =
        get_buffer_value(BufferType::GlobalTmps, PrimitiveType::u32);
    if (stmt->element_type()->is_primitive(PrimitiveTypeID::i32)) {
      val = ir_->rand_i32(global_tmp);
    } else if (stmt->element_type()->is_primitive(PrimitiveTypeID::u32)) {
      val = ir_->rand_u32(global_tmp);
    } else if (stmt->element_type()->is_primitive(PrimitiveTypeID::f32)) {
      val = ir_->rand_f32(global_tmp);
    } else if (stmt->element_type()->is_primitive(PrimitiveTypeID::f16)) {
      auto highp_val = ir_->rand_f32(global_tmp, 11);
      val = ir_->cast(ir_->f16_type(), highp_val);
    } else if (stmt->element_type()->is_primitive(PrimitiveTypeID::f64)) {
      // Exactly 53 random bits in [0,1). Combining the words in f64 avoids
      // requiring shaderInt64 on a device with shaderFloat64.
      auto fp = ir_->get_primitive_type(PrimitiveType::f64);
      auto hi = ir_->cast(fp, ir_->rand_u32(global_tmp));
      auto lo = ir_->make_value(spv::OpShiftRightLogical, ir_->u32_type(),
                                ir_->rand_u32(global_tmp),
                                ir_->uint_immediate_number(ir_->u32_type(), 11));
      val = ir_->add(ir_->mul(hi, ir_->float_immediate_number(fp, 0x1p-32)),
                     ir_->mul(ir_->cast(fp, lo),
                              ir_->float_immediate_number(fp, 0x1p-53)));
    } else if (stmt->element_type()->is_primitive(PrimitiveTypeID::i64) ||
               stmt->element_type()->is_primitive(PrimitiveTypeID::u64)) {
      auto u64 = ir_->get_primitive_type(PrimitiveType::u64);
      auto hi = ir_->cast(u64, ir_->rand_u32(global_tmp));
      auto lo = ir_->cast(u64, ir_->rand_u32(global_tmp));
      auto upper = ir_->make_value(spv::OpShiftLeftLogical, u64, hi,
                                   ir_->uint_immediate_number(ir_->u32_type(), 32));
      val = ir_->cast(ir_->get_primitive_type(stmt->element_type()),
                      ir_->make_value(spv::OpBitwiseOr, u64, upper, lo));
    } else {
      TI_ERROR("SPIR-V random does not support {}",
               stmt->element_type()->to_string());
    }
    ir_->register_value(stmt->raw_name(), val);
  }

  void visit(LinearizeStmt *stmt) override {
    spirv::Value val = ir_->const_i32_zero_;
    for (size_t i = 0; i < stmt->inputs.size(); ++i) {
      spirv::Value strides_val =
          ir_->int_immediate_number(ir_->i32_type(), stmt->strides[i]);
      spirv::Value input_val = ir_->query_value(stmt->inputs[i]->raw_name());
      val = ir_->add(ir_->mul(val, strides_val), input_val);
    }
    ir_->register_value(stmt->raw_name(), val);
  }

  void visit(LoopIndexStmt *stmt) override {
    const auto stmt_name = stmt->raw_name();
    if (stmt->loop->is<OffloadedStmt>()) {
      const auto type = stmt->loop->as<OffloadedStmt>()->task_type;
      if (type == OffloadedTaskType::range_for) {
        TI_ASSERT(stmt->index == 0);
        spirv::Value loop_var = ir_->query_value("ii");
        // spirv::Value val = ir_->add(loop_var, ir_->const_i32_zero_);
        ir_->register_value(stmt_name, loop_var);
      } else if (type == OffloadedTaskType::struct_for) {
        // Phase 1b/1c: depth-1 bitmasked at root. The listgen kernel emits
        // flat cell indices into "ii" (u32). For 1D bitmasked the flat index
        // *is* the per-axis coordinate; for multi-axis bitmasked we decode
        // using the SNode extractors:
        //   axis_value = (flat / extractors[index].acc_shape)
        //                % extractors[index].shape
        // The result is cast to i32 to match LoopIndexStmt's return type so
        // downstream arithmetic on the loop index stays well-typed.
        spirv::Value flat = ir_->query_value("ii");
        const auto *loop_sn = stmt->loop->as<OffloadedStmt>()->snode;
        TI_ASSERT(loop_sn != nullptr);
        const int axis = stmt->index;
        const auto *root = loop_sn->get_root();
        const auto runtime_axes = root->ch.size() == 1
                                      ? root->ch.front()->vulkan_runtime_axes
                                      : 0;
        // The direct hash scan packs the key followed by the local dense
        // indices, even when the children introduce earlier logical axes.
        const SNode *ancestor = loop_sn;
        while (ancestor->type == SNodeType::dense)
          ancestor = ancestor->parent;
        if (ancestor->type == SNodeType::hash && ancestor->parent == root &&
            ancestor != loop_sn) {
          auto coord = grid_coordinate(ancestor, loop_sn, axis, flat);
          ir_->register_value(stmt_name, ir_->cast(ir_->i32_type(), coord));
          return;
        }
        if ((runtime_axes >> 1) ||
            (loop_sn->type == SNodeType::bitmasked && root->ch.size() == 1 &&
             root->ch.front()->vulkan_runtime_block())) {
          auto coord = grid_coordinate(root->ch.front().get(), loop_sn, axis, flat);
          ir_->register_value(stmt_name, ir_->cast(ir_->i32_type(), coord));
          return;
        }
        // Phase 1d-A: the listgen emits a flat index relative to the entire
        // path from root down to the loop SNode, so the per-axis shape used
        // in decoding must be the cumulative `num_elements_from_root` rather
        // than the leaf SNode's local extractor.shape. For depth-1 layouts
        // (Phase 1b/1c) the two values are identical, so this remains
        // backward compatible.
        const int shape =
            (int)loop_sn->extractors[axis].num_elements_from_root;
        int acc_shape = 1;
        for (int j = taichi_max_num_indices - 1; j > axis; --j) {
          int64_t s = loop_sn->extractors[j].num_elements_from_root;
          if (s > 1)
            acc_shape *= (int)s;
        }
        spirv::Value val = flat;
        if (acc_shape > 1) {
          val = ir_->make_value(
              spv::OpUDiv, ir_->u32_type(), val,
              ir_->uint_immediate_number(ir_->u32_type(), acc_shape));
        }
        // With fixed inner strides keep the ordinary flattened list. Its
        // outer coordinate is already bounded by the actual slot count.
        if (axis == 0 && runtime_axes) {
          ir_->register_value(stmt_name, ir_->cast(ir_->i32_type(), val));
          return;
        }
        if (shape == 1) {
          val = ir_->uint_immediate_number(ir_->u32_type(), 0);
        } else if (shape > 1) {
          val = ir_->make_value(
              spv::OpUMod, ir_->u32_type(), val,
              ir_->uint_immediate_number(ir_->u32_type(), shape));
        }
        // Bring back to i32 to match the IR-level type of LoopIndexStmt.
        val = ir_->cast(ir_->i32_type(), val);
        ir_->register_value(stmt_name, val);
      } else {
        TI_NOT_IMPLEMENTED;
      }
    } else if (stmt->loop->is<RangeForStmt>()) {
      TI_ASSERT(stmt->index == 0);
      spirv::Value loop_var = ir_->query_value(stmt->loop->raw_name());
      spirv::Value val = ir_->add(loop_var, ir_->const_i32_zero_);
      ir_->register_value(stmt_name, val);
    } else {
      TI_NOT_IMPLEMENTED;
    }
  }

  void visit(GlobalStoreStmt *stmt) override {
    if (stmt->dest->is<DynamicSharedPtrStmt>()) {
      auto value = ir_->query_value(stmt->val->raw_name());
      if (uses_shared_cas_storage(stmt->dest))
        value = ir_->make_value(
            spv::OpBitcast, ir_->get_primitive_uint_type(stmt->val->ret_type),
            value);
      ir_->store_variable(ir_->query_value(stmt->dest->raw_name()), value);
      return;
    }
    // G9.3a (2026-04-30): bit-pointer write path for quant_array.
    // For a `place` whose parent is a quant_array, the IR pass
    // optimize_bit_struct_stores does NOT rewrite this store (it only
    // fires for bit_struct parents, see
    // taichi/transforms/optimize_bit_struct_stores.cpp:30), so we get a
    // raw GlobalStoreStmt with `is_bit_pointer()` dest. Even a logical
    // store reads the physical word to preserve neighboring cells.
    if (auto *pt = stmt->dest->ret_type->cast<PointerType>();
        pt && pt->is_bit_pointer()) {
      mark_pointer_access(stmt->dest, BufferBind::kAccessReadWrite);
      emit_bit_pointer_store(stmt);
      return;
    }
    spirv::Value val = ir_->query_value(stmt->val->raw_name());

    store_buffer(stmt->dest, val);
  }

  void visit(GlobalLoadStmt *stmt) override {
    if (stmt->src->is<DynamicSharedPtrStmt>()) {
      auto dt = stmt->element_type();
      auto value = ir_->load_variable(ir_->query_value(stmt->src->raw_name()),
                                      local_storage_type(stmt->src, dt));
      if (uses_shared_cas_storage(stmt->src))
        value =
            ir_->make_value(spv::OpBitcast, ir_->get_primitive_type(dt), value);
      ir_->register_value(stmt->raw_name(), value);
      return;
    }
    auto source_value = ir_->query_value(stmt->src->raw_name());
    if (source_value.stype.flag == TypeKind::kPtr &&
        source_value.stype.storage_class == spv::StorageClassFunction) {
      auto value =
          ir_->load_variable(source_value, ir_->value_type(stmt->ret_type));
      ir_->register_value(stmt->raw_name(), value);
      return;
    }
    // G9.2 (2026-04-30): bit-pointer read path for quant_array.
    // Mirrors codegen_llvm.cpp:1609-1648 (`is_bit_pointer()` branch in
    // GlobalLoadStmt) -- load physical word, shift / mask / sign-extend,
    // optionally cast+scale for QuantFixed.
    if (auto *pt = stmt->src->ret_type->cast<PointerType>();
        pt && pt->is_bit_pointer()) {
      mark_pointer_access(stmt->src, BufferBind::kAccessRead);
      emit_bit_pointer_load(stmt);
      return;
    }
    auto dt = stmt->element_type();

    auto val = load_buffer(stmt->src, dt);

    ir_->register_value(stmt->raw_name(), val);
  }

  void visit(ArgLoadStmt *stmt) override {
    if (current_function_ && !function_descriptors_.count(stmt->arg_id.front())) {
      auto value = function_arguments_.at(stmt->arg_id[0]);
      if (stmt->arg_id.size() > 1) {
        std::vector<int> indices(stmt->arg_id.begin() + 1, stmt->arg_id.end());
        auto type =
            current_function_->args_type->get_element_type(stmt->arg_id);
        value = ir_->make_value(spv::OpCompositeExtract, ir_->value_type(type),
                                value, indices);
      }
      ir_->register_value(stmt->raw_name(), value);
      return;
    }
    const auto arg_id = descriptor_path(stmt->arg_id, function_descriptors_);
    const std::vector<int> indices_l(arg_id.begin(), arg_id.begin() + stmt->arg_depth);
    const std::vector<int> indices_r(arg_id.begin() + stmt->arg_depth, arg_id.end());
    const auto arg_type =
        stmt->arg_depth == 0
            ? ctx_attribs_->args_type()->get_element_type(arg_id)
            : ctx_attribs_->argpack_type(indices_l)
                  ->as<lang::StructType>()
                  ->get_element_type(indices_r);
    if (arg_type->is<PointerType>() ||
        (arg_type->is<lang::StructType>() &&
         arg_type->as<lang::StructType>()->elements().size() >= 2 &&
         arg_type->as<lang::StructType>()
             ->get_element_type({1})
             ->is<PointerType>())) {
      // Do not shift! We are indexing the buffers at byte granularity.
      // spirv::Value val =
      //    ir_->int_immediate_number(ir_->i32_type(), offset_in_mem);
      // ir_->register_value(stmt->raw_name(), val);
    } else {
      spirv::Value buffer_val, buffer_value;
      bool is_bool = arg_type->is_primitive(PrimitiveTypeID::u1);
      // `val_type` must be assigned after `get_buffer_value` because
      // `args_struct_types_` needs to be initialized by `get_buffer_value`.
      SType val_type;
      if (stmt->arg_depth > 0) {
        // Inside argpacks, load value from argpack buffer
        buffer_value = get_buffer_value({BufferType::ArgPack, indices_l},
                                        PrimitiveType::i32);
        val_type = is_bool ? ir_->i32_type()
                           : argpack_struct_types_[indices_l][indices_r];
        buffer_val = ir_->make_access_chain(
            ir_->get_pointer_type(val_type, spv::StorageClassUniform),
            buffer_value, indices_r);
      } else {
        // Not in argpacks, load value from args buffer
        buffer_value = get_buffer_value(BufferType::Args, PrimitiveType::i32);
        val_type = is_bool ? ir_->i32_type() : args_struct_types_[arg_id];
        buffer_val = ir_->make_access_chain(
            ir_->get_pointer_type(val_type, spv::StorageClassUniform),
            buffer_value, arg_id);
      }
      buffer_val.flag = ValueKind::kVariablePtr;
      if (!stmt->create_load) {
        ir_->register_value(stmt->raw_name(), buffer_val);
        return;
      }
      spirv::Value val = ir_->load_variable(buffer_val, val_type);
      if (is_bool) {
        val = ir_->make_value(spv::OpINotEqual, ir_->bool_type(), val,
                              ir_->int_immediate_number(ir_->i32_type(), 0));
      }
      ir_->register_value(stmt->raw_name(), val);
    }
  }

  void visit(GetElementStmt *stmt) override {
    spirv::Value val = ir_->query_value(stmt->src->raw_name());
    if (val.stype.flag == TypeKind::kStruct) {
      const auto element_type =
          val.stype.dt->is<lang::StructType>() || val.stype.dt->is<TensorType>()
              ? ir_->value_type(stmt->ret_type.ptr_removed())
              : ir_->from_taichi_type(stmt->element_type(), false);
      val = ir_->make_value(spv::OpCompositeExtract, element_type, val,
                            stmt->index);
      if (stmt->ret_type->is<PointerType>()) {
        auto pointer = ir_->alloca_variable(element_type);
        ir_->store_variable(pointer, val);
        val = pointer;
      }
      ir_->register_value(stmt->raw_name(), val);
      return;
    }
    if (val.stype.flag == TypeKind::kPtr &&
        val.stype.storage_class == spv::StorageClassFunction) {
      auto type = ir_->value_type(stmt->ret_type.ptr_removed());
      val = ir_->make_access_chain(
          ir_->get_pointer_type(type, spv::StorageClassFunction), val,
          stmt->index);
      if (!stmt->ret_type->is<PointerType>())
        val = ir_->load_variable(val, type);
      ir_->register_value(stmt->raw_name(), val);
      return;
    }
    const auto *src_struct_type =
        stmt->src->ret_type.ptr_removed()->as<::taichi::lang::StructType>();
    const size_t byte_offset = src_struct_type->get_element_offset(stmt->index);
    if (stmt->ret_type->is<PointerType>()) {
      if (!is_integral(val.stype.dt)) {
        const auto val_type =
            ir_->get_primitive_type(stmt->ret_type.ptr_removed());
        const auto val_type_ptr =
            ir_->get_pointer_type(val_type, val.stype.storage_class);
        val = ir_->make_access_chain(val_type_ptr, val, stmt->index);
        ir_->register_value(stmt->raw_name(), val);
        return;
      }
      if (byte_offset != 0) {
        if (val.stype.dt == PrimitiveType::u64) {
          val = ir_->add(val, ir_->uint_immediate_number(ir_->u64_type(),
                                                        byte_offset));
        } else {
          val = ir_->add(
              val, ir_->int_immediate_number(val.stype,
                                             static_cast<int>(byte_offset)));
        }
      }
      if (auto it = ptr_to_buffers_.find(stmt->src);
          it != ptr_to_buffers_.end()) {
        ptr_to_buffers_[stmt] = it->second;
      }
      if (auto it = ptr_to_chunk_idx_.find(stmt->src);
          it != ptr_to_chunk_idx_.end()) {
        ptr_to_chunk_idx_[stmt] = it->second;
      }
      return;
    }
    if (is_integral(val.stype.dt)) {
      if (byte_offset != 0) {
        if (val.stype.dt == PrimitiveType::u64) {
          val = ir_->add(val, ir_->uint_immediate_number(ir_->u64_type(),
                                                        byte_offset));
        } else {
          val = ir_->add(
              val, ir_->int_immediate_number(val.stype,
                                             static_cast<int>(byte_offset)));
        }
      }
      ir_->register_value(stmt->raw_name(), val);
      if (auto it = ptr_to_buffers_.find(stmt->src);
          it != ptr_to_buffers_.end()) {
        ptr_to_buffers_[stmt] = it->second;
      }
      if (auto it = ptr_to_chunk_idx_.find(stmt->src);
          it != ptr_to_chunk_idx_.end()) {
        ptr_to_chunk_idx_[stmt] = it->second;
      }
      val = load_buffer(stmt, stmt->ret_type, val);
      ir_->register_value(stmt->raw_name(), val);
      return;
    }
    // Uniform-buffer bool members use i32 slots, just like scalar arguments.
    // The access chain and load must use that physical type before conversion.
    const bool is_bool = stmt->element_type() == PrimitiveType::u1;
    const auto val_type = is_bool ? ir_->i32_type()
                                  : ir_->get_primitive_type(stmt->element_type());
    const auto val_type_ptr =
        ir_->get_pointer_type(val_type, spv::StorageClassUniform);
    val = ir_->make_access_chain(val_type_ptr, val, stmt->index);
    val = ir_->load_variable(val, val_type);
    if (is_bool) {
      val = ir_->cast(ir_->bool_type(), val);
    }
    ir_->register_value(stmt->raw_name(), val);
  }

  void visit(ReturnStmt *stmt) override {
    if (current_function_) {
      if (stmt->values.empty()) {
        finish_void_function();
        return;
      }
      std::vector<Value> values;
      for (auto *value : stmt->values)
        values.push_back(ir_->query_value(value->raw_name()));
      if (tail_loop_ && tail_loop_->fold.op != spv::OpNop) {
        TI_ASSERT(values.size() == 1 && values[0].stype.id == ir_->i32_type().id);
        auto acc = ir_->load_variable(tail_loop_->accumulator, ir_->i32_type());
        values[0] = ir_->make_value(tail_loop_->fold.op, ir_->i32_type(), acc, values[0]);
      }
      size_t index = 0;
      auto result =
          compose_function_value(current_function_->ret_type, values, index);
      TI_ASSERT(index == values.size());
      if (tail_loop_ && tail_loop_->stack) {
        return_to_caller(result);
      } else if (tail_loop_ && tail_loop_->fold.replay) {
        ir_->store_variable(tail_loop_->fold.replay->result, result);
        ir_->make_inst(spv::OpBranch, tail_loop_->merge);
      } else {
        ir_->make_inst(spv::OpReturnValue, result);
      }
      gen_label_ = true;
      return;
    }
    TI_ASSERT(ctx_attribs_->has_rets());
    // The `PrimitiveType::i32` in this function call is a placeholder.
    mark_buffer_access(BufferType::Rets, BufferBind::kAccessWrite);
    auto buffer_value = get_buffer_value(BufferType::Rets, PrimitiveType::i32);
    // Function to store variable using indices provided by
    // `calc_indices_and_store`.
    auto store_variable = [&](int index, const std::vector<int> &indices) {
      auto dt = stmt->element_types()[index];
      auto val_type = ir_->get_primitive_type(dt);
      // Extend u1 values to i32 to be passed to the host.
      if (dt->is_primitive(PrimitiveTypeID::u1))
        val_type = ir_->i32_type();
      spirv::Value buffer_val;
      // Accessing based on `indices` using OpAccessChain.
      buffer_val = ir_->make_access_chain(
          ir_->get_storage_pointer_type(val_type), buffer_value, indices);
      buffer_val.flag = ValueKind::kVariablePtr;
      spirv::Value val = ir_->query_value(stmt->values[index]->raw_name());
      // Extend u1 values to i32 to be passed to the host.
      if (dt->is_primitive(PrimitiveTypeID::u1))
        val = ir_->select(val, ir_->const_i32_one_, ir_->const_i32_zero_);
      ir_->store_variable(buffer_val, val);
    };
    // Function to traverse struct tree in depth-first order recursively to
    // calculate AccessChain indices.
    std::function<void(const taichi::lang::Type *, int &, std::vector<int> &)>
        calc_indices_and_store = [&](const taichi::lang::Type *type, int &index,
                                     std::vector<int> &indices) {
          if (auto struct_type = type->cast<taichi::lang::StructType>()) {
            for (int i = 0; i < struct_type->elements().size(); ++i) {
              indices.push_back(i);
              calc_indices_and_store(struct_type->elements()[i].type, index,
                                     indices);
              indices.pop_back();
            }
          } else if (auto tensor_type =
                         type->cast<taichi::lang::TensorType>()) {
            int num = tensor_type->get_num_elements();
            for (int i = 0; i < num; ++i) {
              indices.push_back(i);
              store_variable(index++, indices);
              indices.pop_back();
            }
          } else {
            store_variable(index++, indices);
          }
        };
    // Launch depth-first traversal using `calc_indices_and_store` on return
    // struct.
    std::vector<int> indices;
    int index = 0;
    for (int i = 0; i < ctx_attribs_->rets_type()->elements().size(); ++i) {
      indices.push_back(i);
      calc_indices_and_store(ctx_attribs_->rets_type()->elements()[i].type,
                             index, indices);
      indices.pop_back();
    }
  }

  void visit(GlobalTemporaryStmt *stmt) override {
    spirv::Value val = ir_->int_immediate_number(ir_->i32_type(), stmt->offset,
                                                 false);  // Named Constant
    ir_->register_value(stmt->raw_name(), val);
    ptr_to_buffers_[stmt] = BufferType::GlobalTmps;
  }

  void visit(ExternalTensorShapeAlongAxisStmt *stmt) override {
    const auto name = stmt->raw_name();
    const auto arg_id = descriptor_path(stmt->arg_id, function_descriptors_);
    const auto axis = stmt->axis;

    spirv::Value var_ptr;
    TI_ASSERT(ctx_attribs_->args_type()
                  ->get_element_type({arg_id})
                  ->is<lang::StructType>());
    std::vector<int> indices = arg_id;
    indices.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
    indices.push_back(axis);
    var_ptr = ir_->make_access_chain(
        ir_->get_pointer_type(ir_->i32_type(), spv::StorageClassUniform),
        get_buffer_value(BufferType::Args, PrimitiveType::i32), indices);
    spirv::Value var = ir_->load_variable(var_ptr, ir_->i32_type());

    ir_->register_value(name, var);
  }

  spirv::Value descriptor_array_byte_bias(const std::vector<int> &arg_id,
                                          int pointer_slot) {
    if (!ctx_attribs_->descriptor_array_offsets)
      return ir_->int_immediate_number(ir_->i32_type(), 0);
    auto indices = arg_id;
    indices.push_back(pointer_slot);
    const auto address = ir_->make_access_chain(
        ir_->get_pointer_type(ir_->u32_type(), spv::StorageClassUniform),
        get_buffer_value(BufferType::Args, PrimitiveType::i32), indices);
    return ir_->make_value(spv::OpBitcast, ir_->i32_type(),
                           ir_->load_variable(address, ir_->u32_type()));
  }

  void visit(ExternalTensorBasePtrStmt *stmt) override {
    const auto arg_id = descriptor_path(stmt->arg_id, function_descriptors_);
    const bool uses_physical_storage =
        caps_->get(DeviceCapability::spirv_has_physical_storage_buffer);
    const int ndarray_ptr_slot =
        stmt->is_grad ? TypeFactory::GRAD_PTR_POS_IN_NDARRAY
                      : TypeFactory::DATA_PTR_POS_IN_NDARRAY;
    if (uses_physical_storage) {
      std::vector<int> indices = arg_id;
      indices.push_back(ndarray_ptr_slot);
      auto address_ptr = ir_->make_access_chain(
          ir_->get_pointer_type(ir_->u64_type(), spv::StorageClassUniform),
          get_buffer_value(BufferType::Args, PrimitiveType::i32), indices);
      ir_->register_value(stmt->raw_name(),
                          ir_->load_variable(address_ptr, ir_->u64_type()));
    } else {
      ir_->register_value(
          stmt->raw_name(),
          descriptor_array_byte_bias(arg_id, ndarray_ptr_slot));
    }

    std::vector<int> ext_arr_id = arg_id;
    if (uses_physical_storage || stmt->is_grad) {
      ext_arr_id.push_back(ndarray_ptr_slot);
    }
    ptr_to_buffers_[stmt] = {BufferType::ExtArr, ext_arr_id};
    if (current_function_)
      function_array_buffers_[{arg_id, stmt->is_grad}] = ptr_to_buffers_[stmt];
  }

  // An invocation binds one layout per array. Select byte strides before
  // applying indices, so address calculation has one live arithmetic path.
  Value affine_byte_offset(ExternalPtrStmt *stmt,
                           const std::vector<int> &arg_id) {
    const auto &shape = stmt->element_shape;
    const int rank = int(stmt->indices.size()) - int(shape.size());
    const auto scalar_bytes =
        uint32_t(data_type_size(stmt->ret_type.ptr_removed()));
    uint32_t element_bytes = scalar_bytes;
    for (int extent : shape)
      element_bytes *= extent;
    const auto type = ir_->i32_type();
    const auto zero = ir_->int_immediate_number(type, 0);
    const auto label = ir_->current_label().id;
    if (label != stride_block_) {
      stride_block_ = label;
      block_strides_.clear();
    }
    auto &strides = block_strides_[{arg_id, stmt->ndim, rank, element_bytes}];
    if (rank && strides.empty()) {
      auto member = [&](int slot) {
        auto path = arg_id;
        path.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
        path.push_back(slot);
        auto pointer = ir_->make_access_chain(
            ir_->get_pointer_type(type, spv::StorageClassUniform),
            get_buffer_value(BufferType::Args, PrimitiveType::i32), path);
        return ir_->load_variable(pointer, type);
      };
      auto affine = ir_->make_value(
          spv::OpINotEqual, ir_->bool_type(),
          member(TypeFactory::affine_mode_pos_in_ndarray(stmt->ndim)), zero);
      auto packed = ir_->uint_immediate_number(type, element_bytes);
      strides.resize(rank);
      for (int i = rank - 1; i >= 0; --i) {
        auto explicit_stride =
            member(TypeFactory::stride_pos_in_ndarray(stmt->ndim, i));
        strides[i] = ir_->select(affine, explicit_stride, packed);
        if (i)
          packed = ir_->mul(packed, member(i));
      }
    }
    Value offset;
    auto append = [&](int i, Value stride) {
      auto index = ir_->query_value(stmt->indices[i]->raw_name());
      auto term = ir_->mul(index, stride);
      offset = offset.id ? ir_->add(offset, term) : term;
    };
    for (int i = 0; i < rank; ++i)
      append(i, strides[i]);
    uint32_t stride = scalar_bytes;
    for (int i = int(shape.size()) - 1; i >= 0; --i) {
      append(rank + i, ir_->uint_immediate_number(type, stride));
      stride *= shape[i];
    }
    return offset.id ? offset : zero;
  }

  void visit(ExternalPtrStmt *stmt) override {
    // Used mostly for transferring data between host (e.g. numpy array) and
    // device.
    spirv::Value linear_offset = ir_->int_immediate_number(ir_->i32_type(), 0);
    const auto *argload = stmt->base_ptr->as<ArgLoadStmt>();
    const auto arg_id = descriptor_path(argload->arg_id, function_descriptors_);
    if (compact_aot_ && stmt->byte_stride == 0 && stmt->runtime_affine) {
      linear_offset = affine_byte_offset(stmt, arg_id);
      if (!stmt->indices.empty() &&
          caps_->get(DeviceCapability::spirv_has_no_integer_wrap_decoration))
        ir_->decorate(spv::OpDecorate, linear_offset,
                      spv::DecorationNoSignedWrap);
    } else {
      const int num_indices = stmt->indices.size();
      const auto &element_shape = stmt->element_shape;
      const int array_rank = num_indices - static_cast<int>(element_shape.size());
      // Row-major flattening starts with index 0. Only subsequent extents
      // multiply a partial index; the leading extent is not an address fact.
      if (num_indices > 0) {
        linear_offset = ir_->cast(ir_->i32_type(),
                                  ir_->query_value(stmt->indices[0]->raw_name()));
      }
      for (int i = 1; i < num_indices; ++i) {
        spirv::Value extent;
        if (i < array_rank) {
          auto path = arg_id;
          path.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
          path.push_back(i);
          auto pointer = ir_->make_access_chain(
              ir_->get_pointer_type(ir_->i32_type(), spv::StorageClassUniform),
              get_buffer_value(BufferType::Args, PrimitiveType::i32), path);
          extent = ir_->load_variable(pointer, ir_->i32_type());
        } else {
          extent = ir_->uint_immediate_number(ir_->i32_type(),
                                              element_shape[i - array_rank]);
        }
        linear_offset = ir_->add(ir_->mul(linear_offset, extent),
                                 ir_->query_value(stmt->indices[i]->raw_name()));
      }
      if (stmt->byte_stride != 0) {
        linear_offset = ir_->mul(
            linear_offset,
            ir_->int_immediate_number(ir_->i32_type(),
                                      static_cast<int>(stmt->byte_stride)));
        if (stmt->byte_offset != 0) {
          linear_offset = ir_->add(
              linear_offset,
              ir_->int_immediate_number(ir_->i32_type(),
                                        static_cast<int>(stmt->byte_offset)));
        }
      } else {
        const size_t element_bytes = data_type_size(stmt->ret_type.ptr_removed());
        if ((element_bytes & (element_bytes - 1)) == 0) {
          linear_offset = ir_->make_value(
              spv::OpShiftLeftLogical, ir_->i32_type(), linear_offset,
              ir_->int_immediate_number(ir_->i32_type(),
                                        log2int(element_bytes)));
        } else {
          linear_offset = ir_->mul(
              linear_offset,
              ir_->int_immediate_number(ir_->i32_type(),
                                        static_cast<int>(element_bytes)));
        }
      }
      if (stmt->byte_stride == 0 && stmt->runtime_affine) {
        std::vector<int> mode_indices = arg_id;
        mode_indices.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
        mode_indices.push_back(
            TypeFactory::affine_mode_pos_in_ndarray(stmt->ndim));
        auto mode_ptr = ir_->make_access_chain(
            ir_->get_pointer_type(ir_->i32_type(), spv::StorageClassUniform),
            get_buffer_value(BufferType::Args, PrimitiveType::i32),
            mode_indices);
        auto mode = ir_->load_variable(mode_ptr, ir_->i32_type());
        auto affine_offset =
            ir_->int_immediate_number(ir_->i32_type(), 0);
        const int num_array_indices =
            num_indices - static_cast<int>(element_shape.size());
        for (int i = 0; i < num_array_indices; ++i) {
          std::vector<int> stride_indices = arg_id;
          stride_indices.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
          stride_indices.push_back(
              TypeFactory::stride_pos_in_ndarray(stmt->ndim, i));
          auto stride_ptr = ir_->make_access_chain(
              ir_->get_pointer_type(ir_->i32_type(), spv::StorageClassUniform),
              get_buffer_value(BufferType::Args, PrimitiveType::i32),
              stride_indices);
          auto stride = ir_->load_variable(stride_ptr, ir_->i32_type());
          auto index = ir_->query_value(stmt->indices[i]->raw_name());
          affine_offset =
              ir_->add(affine_offset, ir_->mul(index, stride));
        }
        auto inner_offset =
            ir_->int_immediate_number(ir_->i32_type(), 0);
        for (int i = 0; i < element_shape.size(); ++i) {
          inner_offset = ir_->mul(
              inner_offset,
              ir_->int_immediate_number(ir_->i32_type(), element_shape[i]));
          inner_offset = ir_->add(
              inner_offset,
              ir_->query_value(
                  stmt->indices[num_array_indices + i]->raw_name()));
        }
        inner_offset = ir_->mul(
            inner_offset,
            ir_->int_immediate_number(
                ir_->i32_type(),
                static_cast<int>(
                    data_type_size(stmt->ret_type.ptr_removed()))));
        affine_offset = ir_->add(affine_offset, inner_offset);
        auto affine_enabled = ir_->make_value(
            spv::OpINotEqual, ir_->bool_type(), mode,
            ir_->int_immediate_number(ir_->i32_type(), 0));
        linear_offset =
            ir_->select(affine_enabled, affine_offset, linear_offset);
      }
      if (caps_->get(DeviceCapability::spirv_has_no_integer_wrap_decoration)) {
        ir_->decorate(spv::OpDecorate, linear_offset,
                      spv::DecorationNoSignedWrap);
      }
    }
    bool uses_physical_storage =
        caps_->get(DeviceCapability::spirv_has_physical_storage_buffer);
    int ndarray_ptr_slot = stmt->is_grad ? TypeFactory::GRAD_PTR_POS_IN_NDARRAY
                                         : TypeFactory::DATA_PTR_POS_IN_NDARRAY;
    if (uses_physical_storage) {
      std::vector<int> indices = arg_id;
      indices.push_back(ndarray_ptr_slot);
      spirv::Value addr_ptr = ir_->make_access_chain(
          ir_->get_pointer_type(ir_->u64_type(), spv::StorageClassUniform),
          get_buffer_value(BufferType::Args, PrimitiveType::i32), indices);
      spirv::Value addr = ir_->load_variable(addr_ptr, ir_->u64_type());
      addr = ir_->add(addr, ir_->make_value(spv::OpSConvert, ir_->u64_type(),
                                            linear_offset));
      ir_->register_value(stmt->raw_name(), addr);
    } else {
      ir_->register_value(
          stmt->raw_name(),
          ctx_attribs_->descriptor_array_offsets
              ? ir_->add(linear_offset,
                         descriptor_array_byte_bias(arg_id, ndarray_ptr_slot))
              : linear_offset);
    }

    if (ctx_attribs_->arg_at(arg_id).is_array) {
      std::vector<int> ext_arr_id = arg_id;
      if (uses_physical_storage || stmt->is_grad) {
        // Physical-storage-buffer ndarray accesses do not need an ExtArr
        // descriptor, but the runtime still needs exact data/grad allocation
        // access metadata to insert dispatch barriers. Non-physical Vulkan
        // uses ExtArr descriptors, so grad accesses also need a distinct
        // binding that points at the ndarray grad allocation.
        ext_arr_id.push_back(ndarray_ptr_slot);
      }
      ptr_to_buffers_[stmt] = {BufferType::ExtArr, ext_arr_id};
      if (current_function_)
        function_array_buffers_[{arg_id, stmt->is_grad}] = ptr_to_buffers_[stmt];
    } else {
      ptr_to_buffers_[stmt] = BufferType::Args;
    }
  }

  void visit(DecorationStmt *stmt) override {
  }

  void visit(UnaryOpStmt *stmt) override {
    const auto operand_name = stmt->operand->raw_name();

    const auto src_dt = stmt->operand->element_type();
    const auto dst_dt = stmt->element_type();
    spirv::SType src_type = ir_->get_primitive_type(src_dt);
    auto dst_type = ir_->value_type(dst_dt.ptr_removed());
    spirv::Value operand_val = ir_->query_value(operand_name);
    spirv::Value val = spirv::Value();

    if (stmt->op_type == UnaryOpType::logic_not) {
      spirv::Value zero =
          ir_->get_zero(src_type);  // Math zero type to left hand side
      if (is_integral(src_dt)) {
        if (is_signed(src_dt)) {
          zero = ir_->int_immediate_number(src_type, 0);
        } else {
          zero = ir_->uint_immediate_number(src_type, 0);
        }
      } else if (is_real(src_dt)) {
        zero = ir_->float_immediate_number(src_type, 0);
      } else {
        TI_NOT_IMPLEMENTED
      }
      val = ir_->cast(dst_type, ir_->eq(operand_val, zero));
    } else if (stmt->op_type == UnaryOpType::neg) {
      operand_val = ir_->cast(dst_type, operand_val);
      if (is_integral(dst_dt)) {
        if (is_signed(dst_dt)) {
          val = ir_->make_value(spv::OpSNegate, dst_type, operand_val);
        } else {
          // Unsigned negation wraps in the destination width. Simplification
          // also produces it from subtraction, including segmented scan bases.
          val = ir_->sub(ir_->uint_immediate_number(dst_type, 0), operand_val);
        }
      } else if (is_real(dst_dt)) {
        val = ir_->make_value(spv::OpFNegate, dst_type, operand_val);
      } else {
        TI_NOT_IMPLEMENTED
      }
    } else if (stmt->op_type == UnaryOpType::rsqrt) {
      const uint32_t InverseSqrt_id = 32;
      if (is_real(src_dt)) {
        val = ir_->call_glsl450(src_type, InverseSqrt_id, operand_val);
        val = ir_->cast(dst_type, val);
      } else {
        TI_NOT_IMPLEMENTED
      }
    } else if (stmt->op_type == UnaryOpType::sgn) {
      const uint32_t FSign_id = 6;
      const uint32_t SSign_id = 7;
      if (is_integral(src_dt)) {
        if (is_signed(src_dt)) {
          val = ir_->call_glsl450(src_type, SSign_id, operand_val);
        } else {
          TI_NOT_IMPLEMENTED
        }
      } else if (is_real(src_dt)) {
        val = ir_->call_glsl450(src_type, FSign_id, operand_val);
      } else {
        TI_NOT_IMPLEMENTED
      }
      val = ir_->cast(dst_type, val);
    } else if (stmt->op_type == UnaryOpType::bit_not) {
      operand_val = ir_->cast(dst_type, operand_val);
      if (is_integral(dst_dt)) {
        val = ir_->make_value(spv::OpNot, dst_type, operand_val);
      } else {
        TI_NOT_IMPLEMENTED
      }
    } else if (stmt->op_type == UnaryOpType::cast_value) {
      const auto *prev = stmt->operand->cast<UnaryOpStmt>();
      // A vector constructor can separate the casts by a store and load of
      // a local lane. A driver can forward that store during optimization.
      if (preserve_float_roundtrips_ && is_real(src_dt) && is_real(dst_dt) &&
          data_type_bits(src_dt) < data_type_bits(dst_dt) &&
          (stmt->operand->is<LocalLoadStmt>() ||
           (prev && prev->op_type == UnaryOpType::cast_value &&
            prev->operand->element_type() == dst_dt))) {
        // Some drivers fold consecutive FConvert instructions to the input.
        // Negating on both sides of the exact widening preserves the rounded
        // value and its zero sign. NoContraction belongs on arithmetic ops.
        auto neg = ir_->make_value(spv::OpFNegate, src_type, operand_val);
        ir_->decorate(spv::OpDecorate, neg, spv::DecorationNoContraction);
        val = ir_->make_value(spv::OpFNegate, dst_type, ir_->cast(dst_type, neg));
        ir_->decorate(spv::OpDecorate, val, spv::DecorationNoContraction);
      } else {
        val = ir_->cast(dst_type, operand_val);
      }
    } else if (stmt->op_type == UnaryOpType::cast_bits) {
      if (data_type_bits(src_dt) == data_type_bits(dst_dt)) {
        val = ir_->make_value(spv::OpBitcast, dst_type, operand_val);
      } else {
        TI_ERROR("bit_cast is only supported between data type with same size");
      }
    } else if (stmt->op_type == UnaryOpType::abs) {
      const uint32_t FAbs_id = 4;
      const uint32_t SAbs_id = 5;
      if (src_type.id == dst_type.id) {
        if (is_integral(src_dt)) {
          if (is_signed(src_dt)) {
            val = ir_->call_glsl450(src_type, SAbs_id, operand_val);
          } else {
            TI_NOT_IMPLEMENTED
          }
        } else if (is_real(src_dt)) {
          val = ir_->call_glsl450(src_type, FAbs_id, operand_val);
        } else {
          TI_NOT_IMPLEMENTED
        }
      } else {
        TI_NOT_IMPLEMENTED
      }
    } else if (stmt->op_type == UnaryOpType::inv) {
      if (is_real(dst_dt)) {
        val = ir_->div(ir_->float_immediate_number(dst_type, 1), operand_val);
      } else {
        TI_NOT_IMPLEMENTED
      }
    } else if (arch_ == Arch::vulkan && src_dt == PrimitiveType::f64 &&
               (stmt->op_type == UnaryOpType::exp ||
                stmt->op_type == UnaryOpType::log)) {
      F64Math math(*ir_);
      val = stmt->op_type == UnaryOpType::exp ? math.exp(operand_val)
                                              : math.log(operand_val);
    } else if (arch_ == Arch::vulkan && src_dt == PrimitiveType::f64 &&
               (stmt->op_type == UnaryOpType::sin ||
                stmt->op_type == UnaryOpType::cos)) {
      val = F64Math(*ir_).trig(operand_val, stmt->op_type == UnaryOpType::cos);
    } else if (stmt->op_type == UnaryOpType::frexp) {
      // FrexpStruct is an SSA composite, with no storage-buffer offsets.
      constexpr uint32_t frexp_struct = 52;
      val = ir_->call_glsl450(dst_type, frexp_struct, operand_val);
    } else if (stmt->op_type == UnaryOpType::popcnt) {
      val = ir_->popcnt(operand_val);
    } else if (stmt->op_type == UnaryOpType::clz) {
      TI_ERROR_IF(data_type_bits(src_dt) != 32,
                  "Vulkan clz requires a 32-bit integer, got {}", src_dt->to_string());
      // FindSMsb counts the leading sign run for negative inputs. FindUMsb
      // treats both input types as bits and returns all ones for zero.
      constexpr uint32_t find_u_msb = 75;
      auto bits = is_signed(src_dt)
                      ? ir_->make_value(spv::OpBitcast, ir_->u32_type(), operand_val)
                      : operand_val;
      auto msb = ir_->call_glsl450(ir_->u32_type(), find_u_msb, bits);
      val = ir_->sub(ir_->uint_immediate_number(ir_->u32_type(), 31), msb);
      if (is_signed(dst_dt)) {
        val = ir_->make_value(spv::OpBitcast, dst_type, val);
      }
    }
#define UNARY_OP_TO_SPIRV(op, instruction, instruction_id, max_bits)           \
  else if (stmt->op_type == UnaryOpType::op) {                                 \
    const uint32_t instruction = instruction_id;                               \
    if (is_real(src_dt)) {                                                     \
      if (data_type_bits(src_dt) > max_bits) {                                 \
        TI_ERROR("Vulkan GLSL.std.450 {} does not support f{} operands "       \
                 "(maximum f{}). Use CPU/CUDA for full precision or "          \
                 "explicitly convert to f{}.", #instruction,                   \
                 data_type_bits(src_dt), max_bits, max_bits);                  \
      }                                                                        \
      val = ir_->call_glsl450(src_type, instruction, operand_val);             \
    } else {                                                                   \
      TI_NOT_IMPLEMENTED                                                       \
    }                                                                          \
  }
    UNARY_OP_TO_SPIRV(round, Round, 1, 64)
    UNARY_OP_TO_SPIRV(floor, Floor, 8, 64)
    UNARY_OP_TO_SPIRV(ceil, Ceil, 9, 64)
    UNARY_OP_TO_SPIRV(sin, Sin, 13, 32)
    UNARY_OP_TO_SPIRV(asin, Asin, 16, 32)
    UNARY_OP_TO_SPIRV(cos, Cos, 14, 32)
    UNARY_OP_TO_SPIRV(acos, Acos, 17, 32)
    UNARY_OP_TO_SPIRV(tan, Tan, 15, 32)
    UNARY_OP_TO_SPIRV(tanh, Tanh, 21, 32)
    UNARY_OP_TO_SPIRV(exp, Exp, 27, 32)
    UNARY_OP_TO_SPIRV(log, Log, 28, 32)
    UNARY_OP_TO_SPIRV(sqrt, Sqrt, 31, 64)
#undef UNARY_OP_TO_SPIRV
    else {TI_NOT_IMPLEMENTED} ir_->register_value(stmt->raw_name(), val);
  }

  void generate_overflow_branch(const spirv::Value &cond_v,
                                const std::string &op,
                                const std::string &tb) {
    spirv::Value cond =
        ir_->ne(cond_v, ir_->cast(cond_v.stype, ir_->const_i32_zero_));
    spirv::Label then_label = ir_->new_label();
    spirv::Label merge_label = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, merge_label,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, cond, then_label, merge_label);
    // then block
    ir_->start_label(then_label);
    ir_->call_debugprintf(
        op + " overflow detected in " + sanitize_format_string(tb), {});
    ir_->make_inst(spv::OpBranch, merge_label);
    // merge label
    ir_->start_label(merge_label);
  }

  spirv::Value generate_uadd_overflow(const spirv::Value &a,
                                      const spirv::Value &b,
                                      const std::string &tb) {
    std::vector<std::tuple<spirv::SType, std::string, size_t>>
        struct_components_;
    struct_components_.emplace_back(a.stype, "result", 0);
    struct_components_.emplace_back(a.stype, "carry",
                                    ir_->get_primitive_type_size(a.stype.dt));
    auto struct_type = ir_->create_struct_type(struct_components_);
    auto add_carry = ir_->make_value(spv::OpIAddCarry, struct_type, a, b);
    auto result =
        ir_->make_value(spv::OpCompositeExtract, a.stype, add_carry, 0);
    auto carry =
        ir_->make_value(spv::OpCompositeExtract, a.stype, add_carry, 1);
    generate_overflow_branch(carry, "Addition", tb);
    return result;
  }

  spirv::Value generate_usub_overflow(const spirv::Value &a,
                                      const spirv::Value &b,
                                      const std::string &tb) {
    std::vector<std::tuple<spirv::SType, std::string, size_t>>
        struct_components_;
    struct_components_.emplace_back(a.stype, "result", 0);
    struct_components_.emplace_back(a.stype, "borrow",
                                    ir_->get_primitive_type_size(a.stype.dt));
    auto struct_type = ir_->create_struct_type(struct_components_);
    auto add_carry = ir_->make_value(spv::OpISubBorrow, struct_type, a, b);
    auto result =
        ir_->make_value(spv::OpCompositeExtract, a.stype, add_carry, 0);
    auto borrow =
        ir_->make_value(spv::OpCompositeExtract, a.stype, add_carry, 1);
    generate_overflow_branch(borrow, "Subtraction", tb);
    return result;
  }

  spirv::Value generate_sadd_overflow(const spirv::Value &a,
                                      const spirv::Value &b,
                                      const std::string &tb) {
    // overflow iff (sign(a) == sign(b)) && (sign(a) != sign(result))
    auto result = ir_->make_value(spv::OpIAdd, a.stype, a, b);
    auto zero = ir_->int_immediate_number(a.stype, 0);
    auto a_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), a, zero);
    auto b_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), b, zero);
    auto r_sign =
        ir_->make_value(spv::OpSLessThan, ir_->bool_type(), result, zero);
    auto a_eq_b =
        ir_->make_value(spv::OpLogicalEqual, ir_->bool_type(), a_sign, b_sign);
    auto a_neq_r = ir_->make_value(spv::OpLogicalNotEqual, ir_->bool_type(),
                                   a_sign, r_sign);
    auto overflow =
        ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), a_eq_b, a_neq_r);
    generate_overflow_branch(overflow, "Addition", tb);
    return result;
  }

  spirv::Value generate_ssub_overflow(const spirv::Value &a,
                                      const spirv::Value &b,
                                      const std::string &tb) {
    // overflow iff (sign(a) != sign(b)) && (sign(a) != sign(result))
    auto result = ir_->make_value(spv::OpISub, a.stype, a, b);
    auto zero = ir_->int_immediate_number(a.stype, 0);
    auto a_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), a, zero);
    auto b_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), b, zero);
    auto r_sign =
        ir_->make_value(spv::OpSLessThan, ir_->bool_type(), result, zero);
    auto a_neq_b = ir_->make_value(spv::OpLogicalNotEqual, ir_->bool_type(),
                                   a_sign, b_sign);
    auto a_neq_r = ir_->make_value(spv::OpLogicalNotEqual, ir_->bool_type(),
                                   a_sign, r_sign);
    auto overflow =
        ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(), a_neq_b, a_neq_r);
    generate_overflow_branch(overflow, "Subtraction", tb);
    return result;
  }

  spirv::Value generate_umul_overflow(const spirv::Value &a,
                                      const spirv::Value &b,
                                      const std::string &tb) {
    // overflow iff high bits != 0
    std::vector<std::tuple<spirv::SType, std::string, size_t>>
        struct_components_;
    struct_components_.emplace_back(a.stype, "low", 0);
    struct_components_.emplace_back(a.stype, "high",
                                    ir_->get_primitive_type_size(a.stype.dt));
    auto struct_type = ir_->create_struct_type(struct_components_);
    auto mul_ext = ir_->make_value(spv::OpUMulExtended, struct_type, a, b);
    auto low = ir_->make_value(spv::OpCompositeExtract, a.stype, mul_ext, 0);
    auto high = ir_->make_value(spv::OpCompositeExtract, a.stype, mul_ext, 1);
    generate_overflow_branch(high, "Multiplication", tb);
    return low;
  }

  spirv::Value generate_smul_overflow(const spirv::Value &a,
                                      const spirv::Value &b,
                                      const std::string &tb) {
    // overflow if high bits are not all sign bit (0 if positive, -1 if
    // negative) or the sign bit of the low bits is not the expected sign bit.
    std::vector<std::tuple<spirv::SType, std::string, size_t>>
        struct_components_;
    struct_components_.emplace_back(a.stype, "low", 0);
    struct_components_.emplace_back(a.stype, "high",
                                    ir_->get_primitive_type_size(a.stype.dt));
    auto struct_type = ir_->create_struct_type(struct_components_);
    auto mul_ext = ir_->make_value(spv::OpSMulExtended, struct_type, a, b);
    auto low = ir_->make_value(spv::OpCompositeExtract, a.stype, mul_ext, 0);
    auto high = ir_->make_value(spv::OpCompositeExtract, a.stype, mul_ext, 1);
    auto zero = ir_->int_immediate_number(a.stype, 0);
    auto minus_one = ir_->int_immediate_number(a.stype, -1);
    auto a_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), a, zero);
    auto b_sign = ir_->make_value(spv::OpSLessThan, ir_->bool_type(), b, zero);
    auto a_not_zero = ir_->ne(a, zero);
    auto b_not_zero = ir_->ne(b, zero);
    auto a_b_not_zero = ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(),
                                        a_not_zero, b_not_zero);
    auto low_sign =
        ir_->make_value(spv::OpSLessThan, ir_->bool_type(), low, zero);
    auto expected_sign = ir_->make_value(spv::OpLogicalNotEqual,
                                         ir_->bool_type(), a_sign, b_sign);
    expected_sign = ir_->make_value(spv::OpLogicalAnd, ir_->bool_type(),
                                    expected_sign, a_b_not_zero);
    auto not_expected_sign = ir_->ne(low_sign, expected_sign);
    auto expected_high = ir_->select(expected_sign, minus_one, zero);
    auto not_expected_high = ir_->ne(high, expected_high);
    auto overflow = ir_->make_value(spv::OpLogicalOr, ir_->bool_type(),
                                    not_expected_high, not_expected_sign);
    generate_overflow_branch(overflow, "Multiplication", tb);
    return low;
  }

  spirv::Value generate_ushl_overflow(const spirv::Value &a,
                                      const spirv::Value &b,
                                      const std::string &tb) {
    // overflow iff a << b >> b != a
    auto result = ir_->make_value(spv::OpShiftLeftLogical, a.stype, a, b);
    auto restore =
        ir_->make_value(spv::OpShiftRightLogical, a.stype, result, b);
    auto overflow = ir_->ne(a, restore);
    generate_overflow_branch(overflow, "Shift left", tb);
    return result;
  }

  spirv::Value generate_sshl_overflow(const spirv::Value &a,
                                      const spirv::Value &b,
                                      const std::string &tb) {
    // overflow iff a << b >> b != a
    auto result = ir_->make_value(spv::OpShiftLeftLogical, a.stype, a, b);
    auto restore =
        ir_->make_value(spv::OpShiftRightArithmetic, a.stype, result, b);
    auto overflow = ir_->ne(a, restore);
    generate_overflow_branch(overflow, "Shift left", tb);
    return result;
  }

  // Fast compilation can skip the algebraic power simplifier. GLSL Pow
  // requires a nonnegative base even for an integral floating exponent.
  bool emit_integral_power(BinaryOpStmt *bin,
                           spirv::Value base,
                           spirv::Value exponent,
                           spirv::Value &out) {
    const auto *literal = bin->rhs->cast<ConstStmt>();
    if (!literal || !is_real(bin->element_type()))
      return false;
    const double n = literal->val.val_cast_to_float64();
    if (!std::isfinite(n) || std::trunc(n) != n)
      return false;
    auto type = base.stype;
    if (std::abs(n) > 64) {
      // Bound shader size even for very large powers. The sign is known
      // from the parity of the constant, with no runtime parity check.
      if (data_type_bits(type.dt) > 32)
        return false;
      constexpr uint32_t kFAbs = 4, kPow = 26;
      auto magnitude = ir_->call_glsl450(type, kFAbs, base);
      out = ir_->call_glsl450(type, kPow, magnitude, exponent);
      if (std::fmod(n, 2.0) != 0) {
        auto negative = ir_->lt(base, ir_->get_zero(type));
        out = ir_->select(negative, ir_->make_value(spv::OpFNegate, type, out), out);
      }
      return true;
    }
    auto one = ir_->float_immediate_number(type, 1.0);
    auto factor = n < 0 ? ir_->div(one, base) : base;
    out = one;
    for (int bits = int(std::abs(n)); bits; bits >>= 1) {
      if (bits & 1)
        out = out.id == one.id ? factor : ir_->mul(out, factor);
      if (bits > 1)
        factor = ir_->mul(factor, factor);
    }
    return true;
  }

  // GLSL Pow is undefined for x < 0 even when the runtime exponent is
  // integral. For represented f32 integers fract(y/2) is exactly 0 or 1/2,
  // including negative exponents and values beyond the i32 range.
  bool emit_runtime_float_power(BinaryOpStmt *bin,
                                spirv::Value base,
                                spirv::Value exponent,
                                spirv::Value &out) {
    if (bin->rhs->is<ConstStmt>() || bin->element_type() != PrimitiveType::f32)
      return false;
    if (const auto *literal = bin->lhs->cast<ConstStmt>();
        literal && literal->val.val_cast_to_float64() > 0)
      return false;
    constexpr uint32_t kFAbs = 4, kFract = 10, kPow = 26;
    const auto type = base.stype;
    auto zero = ir_->get_zero(type);
    auto half = ir_->float_immediate_number(type, 0.5);
    auto one = ir_->float_immediate_number(type, 1.0);
    auto nan = ir_->float_immediate_number(
        type, std::numeric_limits<float>::quiet_NaN());
    auto abs_base = ir_->call_glsl450(type, kFAbs, base);
    auto safe = ir_->select(ir_->eq(exponent, zero), one, abs_base);
    auto magnitude = ir_->call_glsl450(type, kPow, safe, exponent);
    auto parity = ir_->call_glsl450(type, kFract, ir_->mul(exponent, half));
    auto negative =
        ir_->select(ir_->eq(parity, half),
                    ir_->make_value(spv::OpFNegate, type, magnitude),
                    ir_->select(ir_->eq(parity, zero), magnitude, nan));
    out = ir_->select(ir_->lt(base, zero), negative, magnitude);
    return true;
  }

  void visit(BinaryOpStmt *bin) override {
    const auto lhs_name = bin->lhs->raw_name();
    const auto rhs_name = bin->rhs->raw_name();
    const auto bin_name = bin->raw_name();
    const auto op_type = bin->op_type;

    spirv::SType dst_type = ir_->get_primitive_type(bin->element_type());
    spirv::Value lhs_value = ir_->query_value(lhs_name);
    spirv::Value rhs_value = ir_->query_value(rhs_name);
    spirv::Value bin_value = spirv::Value();

    TI_WARN_IF(lhs_value.stype.id != rhs_value.stype.id,
               "${} type {} != ${} type {}\n{}", lhs_name,
               lhs_value.stype.dt->to_string(), rhs_name,
               rhs_value.stype.dt->to_string(), bin->get_tb());

    bool debug = caps_->get(DeviceCapability::spirv_has_non_semantic_info);

    if (debug && op_type == BinaryOpType::add && is_integral(dst_type.dt)) {
      if (is_unsigned(dst_type.dt)) {
        bin_value = generate_uadd_overflow(lhs_value, rhs_value, bin->get_tb());
      } else {
        bin_value = generate_sadd_overflow(lhs_value, rhs_value, bin->get_tb());
      }
      bin_value = ir_->cast(dst_type, bin_value);
    } else if (debug && op_type == BinaryOpType::sub &&
               is_integral(dst_type.dt)) {
      if (is_unsigned(dst_type.dt)) {
        bin_value = generate_usub_overflow(lhs_value, rhs_value, bin->get_tb());
      } else {
        bin_value = generate_ssub_overflow(lhs_value, rhs_value, bin->get_tb());
      }
      bin_value = ir_->cast(dst_type, bin_value);
    } else if (debug && op_type == BinaryOpType::mul &&
               is_integral(dst_type.dt)) {
      if (is_unsigned(dst_type.dt)) {
        bin_value = generate_umul_overflow(lhs_value, rhs_value, bin->get_tb());
      } else {
        bin_value = generate_smul_overflow(lhs_value, rhs_value, bin->get_tb());
      }
      bin_value = ir_->cast(dst_type, bin_value);
    }
#define BINARY_OP_TO_SPIRV_ARTHIMATIC(op, func)  \
  else if (op_type == BinaryOpType::op) {        \
    bin_value = ir_->func(lhs_value, rhs_value); \
    bin_value = ir_->cast(dst_type, bin_value);  \
  }

    else if (op_type == BinaryOpType::add || op_type == BinaryOpType::sub) {
      bin_value = op_type == BinaryOpType::add ? ir_->add(lhs_value, rhs_value)
                                               : ir_->sub(lhs_value, rhs_value);
      // Keep the per-frame rounding of a strict floating-point recurrence.
      if (preserve_float_roundtrips_ && tail_loop_ && tail_loop_->fold.replay &&
          is_real(bin_value.stype.dt))
        ir_->decorate(spv::OpDecorate, bin_value, spv::DecorationNoContraction);
      bin_value = ir_->cast(dst_type, bin_value);
    } else if (op_type == BinaryOpType::mul) {
      bin_value = ir_->mul(lhs_value, rhs_value);
      // A subsequent add/sub must observe the rounded product in strict
      // Vulkan mode, including cancellation in geometric predicates.
      if (preserve_float_roundtrips_ && is_real(bin_value.stype.dt))
        ir_->decorate(spv::OpDecorate, bin_value, spv::DecorationNoContraction);
      bin_value = ir_->cast(dst_type, bin_value);
    }
    BINARY_OP_TO_SPIRV_ARTHIMATIC(div, div)
    BINARY_OP_TO_SPIRV_ARTHIMATIC(mod, mod)
#undef BINARY_OP_TO_SPIRV_ARTHIMATIC

#define BINARY_OP_TO_SPIRV_BITWISE(op, sym)                                \
  else if (op_type == BinaryOpType::op) {                                  \
    bin_value = ir_->make_value(spv::sym, dst_type, lhs_value, rhs_value); \
  }

    else if (debug && op_type == BinaryOpType::bit_shl) {
      if (is_unsigned(dst_type.dt)) {
        bin_value = generate_ushl_overflow(lhs_value, rhs_value, bin->get_tb());
      } else {
        bin_value = generate_sshl_overflow(lhs_value, rhs_value, bin->get_tb());
      }
    }
    else if (dst_type.dt == PrimitiveType::u1 &&
             (op_type == BinaryOpType::bit_and ||
              op_type == BinaryOpType::bit_or ||
              op_type == BinaryOpType::bit_xor)) {
      // IR simplification can retain one-bit operands for predicate bitwise
      // operations. SPIR-V integer bitwise opcodes do not accept OpTypeBool.
      auto opcode = op_type == BinaryOpType::bit_and ? spv::OpLogicalAnd
                    : op_type == BinaryOpType::bit_or ? spv::OpLogicalOr
                                                     : spv::OpLogicalNotEqual;
      bin_value = ir_->make_value(opcode, dst_type, lhs_value, rhs_value);
    }
    BINARY_OP_TO_SPIRV_BITWISE(bit_and, OpBitwiseAnd)
    BINARY_OP_TO_SPIRV_BITWISE(bit_or, OpBitwiseOr)
    BINARY_OP_TO_SPIRV_BITWISE(bit_xor, OpBitwiseXor)
    BINARY_OP_TO_SPIRV_BITWISE(bit_shl, OpShiftLeftLogical)
    // NOTE: `OpShiftRightArithmetic` will treat the first bit as sign bit even
    // it's the unsigned type
    else if (op_type == BinaryOpType::bit_sar) {
      bin_value = ir_->make_value(is_unsigned(dst_type.dt)
                                      ? spv::OpShiftRightLogical
                                      : spv::OpShiftRightArithmetic,
                                  dst_type, lhs_value, rhs_value);
    }
#undef BINARY_OP_TO_SPIRV_BITWISE

#define BINARY_OP_TO_SPIRV_LOGICAL(op, func)     \
  else if (op_type == BinaryOpType::op) {        \
    bin_value = ir_->func(lhs_value, rhs_value); \
    bin_value = ir_->cast(dst_type, bin_value);  \
  }

    BINARY_OP_TO_SPIRV_LOGICAL(cmp_lt, lt)
    BINARY_OP_TO_SPIRV_LOGICAL(cmp_le, le)
    BINARY_OP_TO_SPIRV_LOGICAL(cmp_gt, gt)
    BINARY_OP_TO_SPIRV_LOGICAL(cmp_ge, ge)
    BINARY_OP_TO_SPIRV_LOGICAL(cmp_eq, eq)
    BINARY_OP_TO_SPIRV_LOGICAL(cmp_ne, ne)
    BINARY_OP_TO_SPIRV_LOGICAL(logical_and, logical_and)
    BINARY_OP_TO_SPIRV_LOGICAL(logical_or, logical_or)
#undef BINARY_OP_TO_SPIRV_LOGICAL

#define FLOAT_BINARY_OP_TO_SPIRV_FLOAT_FUNC(op, instruction, instruction_id,   \
                                            max_bits)                          \
  else if (op_type == BinaryOpType::op) {                                      \
    const uint32_t instruction = instruction_id;                               \
    if (is_real(bin->element_type())) {                                        \
      if (data_type_bits(bin->element_type()) > max_bits) {                    \
        TI_ERROR(                                                              \
            "Vulkan GLSL.std.450 {} does not support f{} operands "            \
            "(maximum f{}). Use CPU/CUDA for full precision or explicitly "    \
            "convert to f{}.", #instruction, data_type_bits(bin->element_type()), \
            max_bits, max_bits);                                               \
      }                                                                        \
      bin_value =                                                              \
          ir_->call_glsl450(dst_type, instruction, lhs_value, rhs_value);      \
    } else {                                                                   \
      TI_NOT_IMPLEMENTED                                                       \
    }                                                                          \
  }

    else if (op_type == BinaryOpType::atan2 && arch_ == Arch::vulkan &&
             bin->element_type() == PrimitiveType::f64) {
      bin_value = F64Math(*ir_).atan2(lhs_value, rhs_value);
    }
    FLOAT_BINARY_OP_TO_SPIRV_FLOAT_FUNC(atan2, Atan2, 25, 32)
    else if (op_type == BinaryOpType::pow &&
             (emit_integral_power(bin, lhs_value, rhs_value, bin_value) ||
              emit_runtime_float_power(bin, lhs_value, rhs_value, bin_value))) {
      // The result is ready for registration below.
    }
    FLOAT_BINARY_OP_TO_SPIRV_FLOAT_FUNC(pow, Pow, 26, 32)
#undef FLOAT_BINARY_OP_TO_SPIRV_FLOAT_FUNC

#define BINARY_OP_TO_SPIRV_FUNC(op, S_inst, S_inst_id, U_inst, U_inst_id,      \
                                F_inst, F_inst_id)                             \
  else if (op_type == BinaryOpType::op) {                                      \
    const uint32_t S_inst = S_inst_id;                                         \
    const uint32_t U_inst = U_inst_id;                                         \
    const uint32_t F_inst = F_inst_id;                                         \
    const auto dst_dt = bin->element_type();                                   \
    if (is_integral(dst_dt)) {                                                 \
      if (is_signed(dst_dt)) {                                                 \
        bin_value = ir_->call_glsl450(dst_type, S_inst, lhs_value, rhs_value); \
      } else {                                                                 \
        bin_value = ir_->call_glsl450(dst_type, U_inst, lhs_value, rhs_value); \
      }                                                                        \
    } else if (is_real(dst_dt)) {                                              \
      bin_value = ir_->call_glsl450(dst_type, F_inst, lhs_value, rhs_value);   \
    } else {                                                                   \
      TI_NOT_IMPLEMENTED                                                       \
    }                                                                          \
  }

    BINARY_OP_TO_SPIRV_FUNC(min, SMin, 39, UMin, 38, FMin, 37)
    BINARY_OP_TO_SPIRV_FUNC(max, SMax, 42, UMax, 41, FMax, 40)
#undef BINARY_OP_TO_SPIRV_FUNC
    else if (op_type == BinaryOpType::truediv) {
      lhs_value = ir_->cast(dst_type, lhs_value);
      rhs_value = ir_->cast(dst_type, rhs_value);
      bin_value = ir_->div(lhs_value, rhs_value);
    }
    else {TI_NOT_IMPLEMENTED} ir_->register_value(bin_name, bin_value);
  }

  void visit(TernaryOpStmt *tri) override {
    TI_ASSERT(tri->op_type == TernaryOpType::select);
    spirv::Value op1 = ir_->query_value(tri->op1->raw_name());
    spirv::Value op2 = ir_->query_value(tri->op2->raw_name());
    spirv::Value op3 = ir_->query_value(tri->op3->raw_name());
    spirv::Value tri_val =
        ir_->cast(ir_->get_primitive_type(tri->element_type()),
                  ir_->select(ir_->cast(ir_->bool_type(), op1), op2, op3));
    ir_->register_value(tri->raw_name(), tri_val);
  }

  inline bool ends_with(std::string const &value, std::string const &ending) {
    if (ending.size() > value.size())
      return false;
    return std::equal(ending.rbegin(), ending.rend(), value.rbegin());
  }

  void visit(TexturePtrStmt *stmt) override {
    spirv::Value val;

    const auto arg_id = descriptor_path(
        stmt->arg_load_stmt->as<ArgLoadStmt>()->arg_id, function_descriptors_);
    if (stmt->collection_capacity > 0) {
      spirv::Value array;
      const auto found = argid_to_tex_value_.find(arg_id);
      if (found != argid_to_tex_value_.end()) {
        array = found->second;
      } else {
        const std::uint32_t capacity =
            static_cast<std::uint32_t>(stmt->collection_capacity);
        const std::uint64_t limit = caps_->get(
            DeviceCapability::max_sampled_texture_collection_size);
        TI_ERROR_IF(
            !caps_->get(DeviceCapability::
                            spirv_has_sampled_image_array_non_uniform_indexing) ||
                limit == 0 || sampled_image_descriptor_count_ + capacity > limit,
            "Kernel sampled-image descriptors exceed the Vulkan device limit");
        const int binding = binding_head_++;
        array = ir_->texture_array_argument(
            /*num_channels=*/4, stmt->dimensions, /*descriptor_set=*/0, binding,
            capacity);
        TextureBind bind;
        bind.arg_id = arg_id;
        bind.binding = binding;
        bind.uses_sampling = sampling_textures_.count(arg_id) != 0;
        texture_binds_.push_back(bind);
        argid_to_tex_value_[arg_id] = array;
        sampled_image_descriptor_count_ += capacity;
      }
      auto index = ir_->query_value(stmt->collection_index->raw_name());
      val = ir_->texture_array_access(array, index, stmt->dimensions);
      ir_->register_value(stmt->raw_name(), val);
      return;
    }
    if (argid_to_tex_value_.find(arg_id) != argid_to_tex_value_.end()) {
      val = argid_to_tex_value_.at(arg_id);
    } else {
      if (stmt->is_storage) {
        BufferFormat format = stmt->format;

        int binding = binding_head_++;
        val =
            ir_->storage_image_argument(/*num_channels=*/4, stmt->dimensions,
                                        /*descriptor_set=*/0, binding, format);
        TextureBind bind;
        bind.arg_id = arg_id;
        bind.binding = binding;
        bind.is_storage = true;
        bind.lod = stmt->lod;
        texture_binds_.push_back(bind);
        argid_to_tex_value_[arg_id] = val;
      } else {
        const std::uint64_t limit = caps_->get(
            DeviceCapability::max_sampled_texture_collection_size);
        TI_ERROR_IF(limit != 0 && sampled_image_descriptor_count_ + 1 > limit,
                    "Kernel sampled-image descriptors exceed the Vulkan "
                    "device limit");
        int binding = binding_head_++;
        val = ir_->texture_argument(/*num_channels=*/4, stmt->dimensions,
                                    /*descriptor_set=*/0, binding,
                                    comparison_textures_.count(arg_id) != 0);
        TextureBind bind;
        bind.arg_id = arg_id;
        bind.binding = binding;
        bind.comparison = comparison_textures_.count(arg_id) != 0;
        bind.uses_sampling = sampling_textures_.count(arg_id) != 0;
        texture_binds_.push_back(bind);
        argid_to_tex_value_[arg_id] = val;
        ++sampled_image_descriptor_count_;
      }
    }

    ir_->register_value(stmt->raw_name(), val);
  }

  void visit(TextureOpStmt *stmt) override {
    spirv::Value tex = ir_->query_value(stmt->texture_ptr->raw_name());
    spirv::Value val;
    if (stmt->op == TextureOpType::kSampleCompare) {
      std::vector<spirv::Value> args;
      for (auto *arg : stmt->args) {
        args.push_back(ir_->query_value(arg->raw_name()));
      }
      val = ir_->sample_texture_compare(tex, args);
      ir_->register_value(stmt->raw_name(), val);
    } else if (stmt->op == TextureOpType::kSampleGrad) {
      std::vector<spirv::Value> args;
      for (auto *arg : stmt->args) {
        args.push_back(ir_->query_value(arg->raw_name()));
      }
      val = ir_->sample_texture_grad(tex, args);
      ir_->register_value(stmt->raw_name(), val);
    } else if (stmt->op == TextureOpType::kSampleLod ||
        stmt->op == TextureOpType::kFetchTexel) {
      // Texture Ops
      std::vector<spirv::Value> args;
      for (int i = 0; i < stmt->args.size() - 1; i++) {
        args.push_back(ir_->query_value(stmt->args[i]->raw_name()));
      }
      spirv::Value lod = ir_->query_value(stmt->args.back()->raw_name());
      if (stmt->op == TextureOpType::kSampleLod) {
        // Sample
        val = ir_->sample_texture(tex, args, lod);
      } else if (stmt->op == TextureOpType::kFetchTexel) {
        // Texel fetch
        const auto *ptr = stmt->texture_ptr->as<TexturePtrStmt>();
        const auto arg_id = descriptor_path(
            ptr->arg_load_stmt->as<ArgLoadStmt>()->arg_id, function_descriptors_);
        val = ir_->fetch_texel(tex, args, lod, comparison_textures_.count(arg_id) != 0);
      }
      ir_->register_value(stmt->raw_name(), val);
    } else if (stmt->op == TextureOpType::kLoad ||
               stmt->op == TextureOpType::kStore) {
      // Image Ops
      auto *texture_ptr = stmt->texture_ptr->as<TexturePtrStmt>();
      TI_ASSERT(texture_ptr != nullptr && texture_ptr->is_storage);
      std::vector<spirv::Value> args;
      for (int i = 0; i < stmt->args.size(); i++) {
        args.push_back(ir_->query_value(stmt->args[i]->raw_name()));
      }
      if (stmt->op == TextureOpType::kLoad) {
        // Image Load
        val = ir_->image_load(tex, args, texture_ptr->format);
        ir_->register_value(stmt->raw_name(), val);
      } else if (stmt->op == TextureOpType::kStore) {
        // Image Store
        ir_->image_store(tex, args, texture_ptr->format);
      }
    } else {
      TI_NOT_IMPLEMENTED;
    }
  }

  const AllocaStmt *shared_allocation(const Stmt *ptr) const {
    if (const auto *element = ptr->cast<MatrixPtrStmt>()) {
      ptr = element->origin;
    }
    const auto *alloca = ptr->cast<AllocaStmt>();
    return alloca && alloca->is_shared ? alloca : nullptr;
  }

  bool uses_shared_cas_storage(const Stmt *ptr) const {
    if (auto *dynamic = ptr->cast<DynamicSharedPtrStmt>())
      return model_shared_cas_.count(dynamic->allocation_id) != 0;
    return !shared_cas_allocations_.empty() &&
           shared_cas_allocations_.count(shared_allocation(ptr)) != 0;
  }

  spirv::SType local_storage_type(const Stmt *ptr, DataType dt) {
    return uses_shared_cas_storage(ptr) ? ir_->get_primitive_uint_type(dt)
                                       : ir_->get_primitive_type(dt);
  }

  bool has_native_float_atomic(AtomicOpType op, DataType dt, bool shared) const {
    const bool add = op == AtomicOpType::add || op == AtomicOpType::sub;
    const bool minmax = op == AtomicOpType::min || op == AtomicOpType::max;
    using cap = DeviceCapability;
    if (dt->is_primitive(PrimitiveTypeID::f16)) {
      return (add && caps_->get(shared ? cap::spirv_has_shared_atomic_float16_add
                                      : cap::spirv_has_atomic_float16_add)) ||
             (minmax &&
              caps_->get(shared ? cap::spirv_has_shared_atomic_float16_minmax
                                : cap::spirv_has_atomic_float16_minmax));
    }
    if (dt->is_primitive(PrimitiveTypeID::f32)) {
      return (add && caps_->get(shared ? cap::spirv_has_shared_atomic_float_add
                                      : cap::spirv_has_atomic_float_add)) ||
             (minmax &&
              caps_->get(shared ? cap::spirv_has_shared_atomic_float_minmax
                                : cap::spirv_has_atomic_float_minmax));
    }
    if (dt->is_primitive(PrimitiveTypeID::f64)) {
      return (add && caps_->get(shared ? cap::spirv_has_shared_atomic_float64_add
                                      : cap::spirv_has_atomic_float64_add)) ||
             (minmax &&
              caps_->get(shared ? cap::spirv_has_shared_atomic_float64_minmax
                                : cap::spirv_has_atomic_float64_minmax));
    }
    return false;
  }

  void record_sparse_mutation(SNode *node) {
    auto &target = task_attribs_.sparse_mutation_snode_id;
    const int id = node ? node->id : TaskAttributes::kSparseMutationUnknown;
    if (target == TaskAttributes::kSparseMutationNone)
      target = id;
    else if (target != id)
      target = TaskAttributes::kSparseMutationUnknown;
    task_attribs_.may_mutate_sparse_topology = true;
  }

  // Run once for this task and each reachable helper body, independently of
  // the number of descriptor bindings. Reuse the same walk for list effects.
  std::vector<Stmt *> collect_resource_usage(IRNode *body) {
    std::vector<Stmt *> queries;
    auto uses = irpass::analysis::gather_statements(body, [&](Stmt *item) {
      if (listgen_reuse_) {
        if (auto *lookup = item->cast<SNodeLookupStmt>()) {
          if (lookup->activate)
            record_sparse_mutation(lookup->snode);
        } else if (auto *op = item->cast<SNodeOpStmt>()) {
          if (op->op_type == SNodeOpType::activate ||
              op->op_type == SNodeOpType::deactivate ||
              op->op_type == SNodeOpType::append ||
              op->op_type == SNodeOpType::allocate ||
              op->op_type == SNodeOpType::clear)
            record_sparse_mutation(op->snode);
        }
      }
      if (const auto *atomic = item->cast<AtomicOpStmt>()) {
        const auto *alloca = shared_allocation(atomic->dest);
        const auto *dynamic = atomic->dest->cast<DynamicSharedPtrStmt>();
        if (alloca || dynamic) {
          const auto dt = atomic->dest->element_type().ptr_removed();
          if (atomic->op_type == AtomicOpType::mul && is_integral(dt)) {
            const auto bits = data_type_bits(dt);
            TI_ERROR_IF(bits != 32 && bits != 64,
                        "Vulkan Workgroup atomic_mul({}) requires a 32-bit "
                        "or 64-bit integer",
                        dt->to_string());
            TI_ERROR_IF(
                bits == 64 &&
                    (!caps_->get(DeviceCapability::spirv_has_int64) ||
                     !caps_->get(DeviceCapability::spirv_has_shared_atomic_int64)),
                "Vulkan Workgroup atomic_mul({}) requires spirv_has_int64 "
                "and spirv_has_shared_atomic_int64", dt->to_string());
          }
          if ((dt == PrimitiveType::f32 || dt == PrimitiveType::f64) &&
              !has_native_float_atomic(atomic->op_type, dt, true)) {
            // One allocation must use one physical element type. If any operation
            // needs integer CAS, all its loads, stores and atomics use that type.
            // Other allocations retain their native floating-point fast path.
            if (dynamic)
              model_shared_cas_.insert(dynamic->allocation_id);
            else
              shared_cas_allocations_.insert(alloca);
          }
        }
      }
      if (auto *call = item->cast<FuncCallStmt>()) {
        for (auto *arg : call->args)
          if (auto *ptr = arg->cast<TexturePtrStmt>(); ptr && !ptr->is_storage)
            return true;
      }
      if (auto *op = item->cast<InternalFuncStmt>();
          op && (op->func_name == "vulkan_ray_query_closest" ||
                 op->func_name == "vulkan_ray_query_candidate" ||
                 op->func_name == "vulkan_ray_query_committed"))
        queries.push_back(op);
      return item->is<TextureOpStmt>();
    });
    if (!queries.empty())
      collect_ray_query_result_masks(body, queries);
    return uses;
  }

  // Decide the sampler type before emitting any function. A formal may reach
  // several entry bindings. Propagate one path at a time, even through cycles,
  // without enumerating combinations of unrelated resources.
  void collect_texture_uses(const std::vector<Stmt *> &uses,
                            int formal = -1,
                            const std::vector<int> &root = {}) {
    for (auto *item : uses) {
      if (auto *call = item->cast<FuncCallStmt>()) {
        auto &layout = function_layout(call->func);
        for (const auto &[operand, index] : layout.descriptor_operands) {
          if (call->func->parameter_list[index].ptype != ParameterType::kTexture)
            continue;
          auto *ptr = call->args.at(operand)->as<TexturePtrStmt>();
          const auto &path = ptr->arg_load_stmt->as<ArgLoadStmt>()->arg_id;
          if (formal >= 0 && path.front() != formal)
            continue;
          const auto &binding = formal < 0 ? path : root;
          if (texture_paths_.emplace(call->func, index, binding).second)
            collect_texture_uses(layout.texture_uses, index, binding);
        }
        continue;
      }
      auto *op = item->as<TextureOpStmt>();
      auto *ptr = op->texture_ptr->as<TexturePtrStmt>();
      const auto &path = ptr->arg_load_stmt->as<ArgLoadStmt>()->arg_id;
      if (formal >= 0 && path.front() != formal)
        continue;
      const auto &binding = formal < 0 ? path : root;
      if (op->op == TextureOpType::kSampleCompare) {
        comparison_textures_.insert(binding);
        sampling_textures_.insert(binding);
      } else if (op->op == TextureOpType::kSampleLod ||
                 op->op == TextureOpType::kSampleGrad) {
        filtered_textures_.insert(binding);
        sampling_textures_.insert(binding);
      }
    }
  }

  void collect_ray_query_result_masks(IRNode *body,
                                      const std::vector<Stmt *> &calls) {
    constexpr std::uint32_t kAllRayQueryMembers = (1u << 9) - 1u;
    const auto usages = irpass::analysis::gather_statement_usages(body);
    for (Stmt *call : calls) {
      std::uint32_t mask = 0;
      if (const auto found = usages.find(call); found != usages.end()) {
        for (const auto &[user, operand_index] : found->second) {
          const auto *element = user->cast<GetElementStmt>();
          if (operand_index != 0 || element == nullptr ||
              element->src != call || element->index.size() != 1 ||
              element->index[0] < 0 || element->index[0] >= 9) {
            mask = kAllRayQueryMembers;
            break;
          }
          mask |= 1u << element->index[0];
        }
      }
      ray_query_result_masks_[call] = mask;
    }
  }

  void visit(AccelerationStructurePtrStmt *stmt) override {
    const auto arg_id = descriptor_path(
        stmt->arg_load_stmt->as<ArgLoadStmt>()->arg_id, function_descriptors_);
    spirv::Value value;
    if (const auto found = argid_to_acceleration_structure_value_.find(arg_id);
        found != argid_to_acceleration_structure_value_.end()) {
      value = found->second;
    } else {
      const int binding = binding_head_++;
      value = ir_->acceleration_structure_argument(
          /*descriptor_set=*/0, binding);
      acceleration_structure_binds_.push_back({arg_id, binding});
      argid_to_acceleration_structure_value_[arg_id] = value;
    }
    ir_->register_value(stmt->raw_name(), value);
  }

  void visit(InternalFuncStmt *stmt) override {
    spirv::Value val;

    if (stmt->func_name == "private_atomic_add_f32") {
      val = ir_->add(ir_->query_value(stmt->args[0]->raw_name()),
                     ir_->query_value(stmt->args[1]->raw_name()));
      ir_->decorate(spv::OpDecorate, val, spv::DecorationNoContraction);
    } else if (stmt->func_name == "vulkan_ray_query_closest" ||
        stmt->func_name == "vulkan_ray_query_initialize") {
      std::vector<spirv::Value> args;
      args.reserve(stmt->args.size() - 1);
      for (std::size_t index = 1; index < stmt->args.size(); ++index) {
        args.push_back(ir_->query_value(stmt->args[index]->raw_name()));
      }
      const auto acceleration = ir_->query_value(stmt->args[0]->raw_name());
      val = stmt->func_name == "vulkan_ray_query_initialize"
                ? ir_->ray_query_initialize(acceleration, args)
                : ir_->ray_query_closest(acceleration, args, stmt->ret_type,
                                         ray_query_result_masks_.at(stmt));
    } else if (stmt->func_name == "vulkan_ray_query_proceed" ||
               stmt->func_name == "vulkan_ray_query_candidate" ||
               stmt->func_name == "vulkan_ray_query_committed" ||
               stmt->func_name == "vulkan_ray_query_confirm") {
      const auto *owner = stmt->args[0]->cast<InternalFuncStmt>();
      TI_ERROR_IF(owner == nullptr ||
                      owner->func_name != "vulkan_ray_query_initialize",
                  "Vulkan query state must be a direct scoped SSA resource.");
      const auto query = ir_->query_value(owner->raw_name());
      if (stmt->func_name == "vulkan_ray_query_proceed") {
        val = ir_->ray_query_proceed(query);
      } else if (stmt->func_name == "vulkan_ray_query_confirm") {
        ir_->ray_query_confirm(query);
        val = ir_->int_immediate_number(ir_->i32_type(), 0);
      } else {
        val = ir_->ray_query_result(query, stmt->ret_type,
                                    ray_query_result_masks_.at(stmt),
                                    stmt->func_name == "vulkan_ray_query_committed");
      }
    } else if (stmt->func_name ==
               "vulkan_cooperative_matrix_mma_f16_f32") {
      TI_ERROR_IF(
          !caps_->get(DeviceCapability::spirv_has_cooperative_matrix),
          "Vulkan cooperative-matrix MMA is unavailable on this device.");
      TI_ERROR_IF(stmt->args.size() != 9,
                  "Vulkan cooperative-matrix MMA expects nine operands.");
      for (std::size_t index = 0; index < 4; ++index) {
        TI_ERROR_IF(!stmt->args[index]->is<ExternalTensorBasePtrStmt>(),
                    "Vulkan cooperative-matrix operands must be compact "
                    "matrix-element ndarrays.");
      }
      TI_ERROR_IF(!stmt->args[4]->is<LoopIndexStmt>(),
                  "Vulkan cooperative-matrix lane must be the direct range "
                  "loop index.");
      const auto constant_i32 = [&](std::size_t index,
                                    const char *name) -> std::int32_t {
        TI_ERROR_IF(!stmt->args[index]->is<ConstStmt>(),
                    "Vulkan cooperative-matrix {} must be compile-time "
                    "constant.",
                    name);
        return stmt->args[index]->as<ConstStmt>()->val.val_int32();
      };
      const std::int32_t m = constant_i32(5, "M");
      const std::int32_t n = constant_i32(6, "N");
      const std::int32_t k = constant_i32(7, "K");
      const std::int32_t subgroup_size = constant_i32(8, "subgroup size");
      TI_ERROR_IF(m <= 0 || n <= 0 || k <= 0 || subgroup_size <= 0,
                  "Vulkan cooperative-matrix dimensions and subgroup size "
                  "must be positive.");
      const CooperativeMatrixRequirement requirement{
          static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(n),
          static_cast<std::uint32_t>(k),
          static_cast<std::uint32_t>(subgroup_size)};
      auto &requirements = task_attribs_.cooperative_matrix_requirements;
      if (std::find(requirements.begin(), requirements.end(), requirement) ==
          requirements.end())
        requirements.push_back(requirement);

      auto *offloaded = stmt->parent ? stmt->parent->parent_stmt() : nullptr;
      TI_ERROR_IF(offloaded == nullptr || !offloaded->is<OffloadedStmt>() ||
                      offloaded->as<OffloadedStmt>()->task_type !=
                          OffloadedTaskType::range_for,
                  "Vulkan cooperative-matrix MMA must be a top-level dense "
                  "range-loop operation.");
      auto *range = offloaded->as<OffloadedStmt>();
      TI_ERROR_IF(!range->const_begin || range->begin_value != 0 ||
                      !range->const_end ||
                      range->end_value % subgroup_size != 0 ||
                      range->block_dim % subgroup_size != 0,
                  "Vulkan cooperative-matrix range must start at zero and "
                  "have compile-time length and block_dim divisible by the "
                  "device subgroup size {}.",
                  subgroup_size);

      const auto lane = ir_->query_value(stmt->args[4]->raw_name());
      const auto tile_index = ir_->div(
          lane, ir_->int_immediate_number(ir_->i32_type(), subgroup_size));
      const auto byte_offset = [&](std::int64_t bytes_per_tile) {
        TI_ERROR_IF(bytes_per_tile > (std::numeric_limits<std::int32_t>::max)(),
                    "Vulkan cooperative-matrix tile byte size overflow.");
        return ir_->mul(
            tile_index,
            ir_->int_immediate_number(ir_->i32_type(), bytes_per_tile));
      };

      mark_pointer_access(stmt->args[0], BufferBind::kAccessRead);
      mark_pointer_access(stmt->args[1], BufferBind::kAccessRead);
      mark_pointer_access(stmt->args[2], BufferBind::kAccessRead);
      mark_pointer_access(stmt->args[3], BufferBind::kAccessWrite);
      const auto a_pointer = at_buffer(
          stmt->args[0], PrimitiveType::f16,
          byte_offset(static_cast<std::int64_t>(m) * k * sizeof(std::uint16_t)));
      const auto b_pointer = at_buffer(
          stmt->args[1], PrimitiveType::f16,
          byte_offset(static_cast<std::int64_t>(k) * n * sizeof(std::uint16_t)));
      const auto c_pointer = at_buffer(
          stmt->args[2], PrimitiveType::f32,
          byte_offset(static_cast<std::int64_t>(m) * n * sizeof(float)));
      const auto output_pointer = at_buffer(
          stmt->args[3], PrimitiveType::f32,
          byte_offset(static_cast<std::int64_t>(m) * n * sizeof(float)));

      const auto a_type = ir_->cooperative_matrix_type(
          ir_->f16_type(), m, k, spv::CooperativeMatrixUseMatrixAKHR);
      const auto b_type = ir_->cooperative_matrix_type(
          ir_->f16_type(), k, n, spv::CooperativeMatrixUseMatrixBKHR);
      const auto accumulator_type = ir_->cooperative_matrix_type(
          ir_->f32_type(), m, n,
          spv::CooperativeMatrixUseMatrixAccumulatorKHR);
      const auto a = ir_->cooperative_matrix_load(
          a_type, a_pointer, spv::CooperativeMatrixLayoutRowMajorKHR, k);
      const auto b = ir_->cooperative_matrix_load(
          b_type, b_pointer, spv::CooperativeMatrixLayoutRowMajorKHR, n);
      const auto c = ir_->cooperative_matrix_load(
          accumulator_type, c_pointer,
          spv::CooperativeMatrixLayoutRowMajorKHR, n);
      const auto result = ir_->cooperative_matrix_mul_add(
          accumulator_type, a, b, c,
          spv::CooperativeMatrixOperandsMaskNone);
      ir_->cooperative_matrix_store(
          output_pointer, result, spv::CooperativeMatrixLayoutRowMajorKHR, n);
      val = ir_->const_i32_zero_;
    } else if (stmt->func_name == "composite_extract_0") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->f32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 0);
    } else if (stmt->func_name == "composite_extract_1") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->f32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 1);
    } else if (stmt->func_name == "composite_extract_2") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->f32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 2);
    } else if (stmt->func_name == "composite_extract_3") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->f32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 3);
    } else if (stmt->func_name == "composite_extract_i32_0") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->i32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 0);
    } else if (stmt->func_name == "composite_extract_i32_1") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->i32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 1);
    } else if (stmt->func_name == "composite_extract_i32_2") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->i32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 2);
    } else if (stmt->func_name == "composite_extract_i32_3") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->i32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 3);
    } else if (stmt->func_name == "composite_extract_u32_0") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->u32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 0);
    } else if (stmt->func_name == "composite_extract_u32_1") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->u32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 1);
    } else if (stmt->func_name == "composite_extract_u32_2") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->u32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 2);
    } else if (stmt->func_name == "composite_extract_u32_3") {
      val = ir_->make_value(spv::OpCompositeExtract, ir_->u32_type(),
                            ir_->query_value(stmt->args[0]->raw_name()), 3);
    }

    const std::unordered_set<std::string> reduction_ops{
        "subgroupAdd", "subgroupMul", "subgroupMin", "subgroupMax",
        "subgroupAnd", "subgroupOr",  "subgroupXor"};

    const std::unordered_set<std::string> inclusive_scan_ops{
        "subgroupInclusiveAdd", "subgroupInclusiveMul", "subgroupInclusiveMin",
        "subgroupInclusiveMax", "subgroupInclusiveAnd", "subgroupInclusiveOr",
        "subgroupInclusiveXor"};

    const std::unordered_set<std::string> shuffle_ops{
        "subgroupShuffleDown", "subgroupShuffleUp", "subgroupShuffle",
        "subgroupShuffleXor"};

    if (stmt->func_name == "workgroupBarrier") {
      // block.sync() also publishes field and ndarray writes across lanes.
      // SPIR-V groups storage buffers under UniformMemory.
      ir_->make_inst(
          spv::OpControlBarrier,
          ir_->int_immediate_number(ir_->i32_type(), spv::ScopeWorkgroup),
          ir_->int_immediate_number(ir_->i32_type(), spv::ScopeWorkgroup),
          ir_->int_immediate_number(
              ir_->i32_type(), spv::MemorySemanticsWorkgroupMemoryMask |
                                   spv::MemorySemanticsUniformMemoryMask |
                                   spv::MemorySemanticsAcquireReleaseMask));
      val = ir_->const_i32_zero_;
    } else if (stmt->func_name == "localInvocationId") {
      val = ir_->cast(ir_->i32_type(), ir_->get_local_invocation_id(0));
    } else if (stmt->func_name == "vkGlobalThreadIdx") {
      val = ir_->cast(ir_->i32_type(), ir_->get_global_invocation_id(0));
    } else if (stmt->func_name == "workgroupMemoryBarrier") {
      ir_->make_inst(
          spv::OpMemoryBarrier,
          ir_->int_immediate_number(ir_->i32_type(), spv::ScopeWorkgroup),
          ir_->int_immediate_number(
              ir_->i32_type(), spv::MemorySemanticsWorkgroupMemoryMask |
                                   spv::MemorySemanticsAcquireReleaseMask));
      val = ir_->const_i32_zero_;
    } else if (stmt->func_name == "subgroupElect") {
      val = ir_->cast(ir_->i32_type(), ir_->subgroup_elect());
    } else if (stmt->func_name == "subgroupBarrier") {
      ir_->make_inst(
          spv::OpControlBarrier,
          ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup),
          ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup),
          ir_->const_i32_zero_);
      val = ir_->const_i32_zero_;
    } else if (stmt->func_name == "subgroupMemoryBarrier") {
      ir_->make_inst(
          spv::OpMemoryBarrier,
          ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup),
          ir_->const_i32_zero_);
      val = ir_->const_i32_zero_;
    } else if (stmt->func_name == "subgroupSize") {
      val = ir_->cast(ir_->i32_type(), ir_->get_subgroup_size());
    } else if (stmt->func_name == "subgroupInvocationId") {
      val = ir_->cast(ir_->i32_type(), ir_->get_subgroup_invocation_id());
    } else if (stmt->func_name == "subgroupBroadcast") {
      auto value = ir_->query_value(stmt->args[0]->raw_name());
      auto index = ir_->query_value(stmt->args[1]->raw_name());
      val = ir_->make_value(
          spv::OpGroupNonUniformBroadcast, value.stype,
          ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup), value,
          index);
    } else if (reduction_ops.find(stmt->func_name) != reduction_ops.end() ||
               inclusive_scan_ops.find(stmt->func_name) !=
                   inclusive_scan_ops.end()) {
      auto arg = ir_->query_value(stmt->args[0]->raw_name());
      spv::Op spv_op;

      if (ends_with(stmt->func_name, "Add")) {
        if (is_integral(stmt->args[0]->ret_type)) {
          spv_op = spv::OpGroupNonUniformIAdd;
        } else {
          spv_op = spv::OpGroupNonUniformFAdd;
        }
      } else if (ends_with(stmt->func_name, "Mul")) {
        if (is_integral(stmt->args[0]->ret_type)) {
          spv_op = spv::OpGroupNonUniformIMul;
        } else {
          spv_op = spv::OpGroupNonUniformFMul;
        }
      } else if (ends_with(stmt->func_name, "Min")) {
        if (is_integral(stmt->args[0]->ret_type)) {
          if (is_signed(stmt->args[0]->ret_type)) {
            spv_op = spv::OpGroupNonUniformSMin;
          } else {
            spv_op = spv::OpGroupNonUniformUMin;
          }
        } else {
          spv_op = spv::OpGroupNonUniformFMin;
        }
      } else if (ends_with(stmt->func_name, "Max")) {
        if (is_integral(stmt->args[0]->ret_type)) {
          if (is_signed(stmt->args[0]->ret_type)) {
            spv_op = spv::OpGroupNonUniformSMax;
          } else {
            spv_op = spv::OpGroupNonUniformUMax;
          }
        } else {
          spv_op = spv::OpGroupNonUniformFMax;
        }
      } else if (ends_with(stmt->func_name, "And")) {
        spv_op = spv::OpGroupNonUniformBitwiseAnd;
      } else if (ends_with(stmt->func_name, "Or")) {
        spv_op = spv::OpGroupNonUniformBitwiseOr;
      } else if (ends_with(stmt->func_name, "Xor")) {
        spv_op = spv::OpGroupNonUniformBitwiseXor;
      } else {
        TI_ERROR("Unsupported operation: {}", stmt->func_name);
      }

      const spv::GroupOperation group_op =
          reduction_ops.find(stmt->func_name) != reduction_ops.end()
              ? spv::GroupOperationReduce
              : spv::GroupOperationInclusiveScan;

      val = ir_->subgroup_arithmetic(spv_op, group_op, arg);
    } else if (shuffle_ops.find(stmt->func_name) != shuffle_ops.end()) {
      const auto dtype = stmt->args[0]->ret_type;
      TI_ERROR_IF(dtype != PrimitiveType::i32 && dtype != PrimitiveType::u32 &&
                      dtype != PrimitiveType::f32,
                  "{} supports scalar i32, u32, or f32 values", stmt->func_name);
      auto arg0 = ir_->query_value(stmt->args[0]->raw_name());
      auto arg1 = ir_->query_value(stmt->args[1]->raw_name());
      spv::Op spv_op;

      if (ends_with(stmt->func_name, "Down")) {
        spv_op = spv::OpGroupNonUniformShuffleDown;
      } else if (ends_with(stmt->func_name, "Up")) {
        spv_op = spv::OpGroupNonUniformShuffleUp;
      } else if (ends_with(stmt->func_name, "Shuffle")) {
        spv_op = spv::OpGroupNonUniformShuffle;
      } else if (ends_with(stmt->func_name, "Xor")) {
        spv_op = spv::OpGroupNonUniformShuffleXor;
      } else {
        TI_ERROR("Unsupported operation: {}", stmt->func_name);
      }

      val = ir_->subgroup_shuffle(spv_op, arg0, arg1);
    }
    // An unmatched intrinsic must never register the default Value (ID zero):
    // that would emit invalid SPIR-V and can crash the driver's compiler.
    TI_ERROR_IF(val.id == 0,
                "Internal operation '{}' is not implemented by SPIR-V codegen.",
                stmt->func_name);
    ir_->register_value(stmt->raw_name(), val);
  }

  static const SNode *dense_reduction_place(Stmt *ptr) {
    auto *field = ptr->cast<GetChStmt>();
    const auto *leaf = field ? field->output_snode : nullptr;
    if (!leaf || !leaf->is_place() || !leaf->is_path_all_dense ||
        leaf->is_bit_level || field->is_bit_vectorized ||
        field->ret_type.ptr_removed() != leaf->dt)
      return nullptr;
    return leaf;
  }

  // Even a literal index can reach SPIR-V as a tree of offset arithmetic.
  // Prove every lookup constant, including outer dimensions of tiled layouts.
  static bool constant_dense_address(Stmt *ptr) {
    std::vector<Stmt *> pending{ptr};
    std::unordered_set<Stmt *> seen;
    while (!pending.empty()) {
      auto *item = pending.back();
      pending.pop_back();
      if (!item || !seen.insert(item).second)
        continue;
      if (item->is<ConstStmt>() || item->is<GetRootStmt>())
        continue;
      if (auto *field = item->cast<GetChStmt>()) {
        pending.push_back(field->input_ptr);
      } else if (auto *lookup = item->cast<SNodeLookupStmt>()) {
        if (!lookup->snode->is_path_all_dense || !lookup->input_index)
          return false;
        pending.push_back(lookup->input_snode);
        pending.push_back(lookup->input_index);
      } else if (item->is<UnaryOpStmt>() || item->is<BinaryOpStmt>() ||
                 item->is<LinearizeStmt>()) {
        for (int i = 0; i < item->num_operands(); ++i)
          pending.push_back(item->operand(i));
      } else {
        return false;
      }
    }
    return true;
  }

  // Fast lowering may leave a literal cell as (0 + index * stride).
  // Accept only bounded, nonnegative i32 arithmetic. The sentinel means
  // that the update needs exclusive use of its entire place.
  static int reduction_cell_index(Stmt *index, int depth = 0) {
    if (depth > 8 || index->ret_type != PrimitiveType::i32)
      return -1;
    if (auto *constant = index->cast<ConstStmt>()) {
      const int value = constant->val.val_int();
      return value >= 0 ? value : -1;
    }
    auto *expr = index->cast<BinaryOpStmt>();
    if (!expr || (expr->op_type != BinaryOpType::add &&
                  expr->op_type != BinaryOpType::mul))
      return -1;
    const int64_t lhs = reduction_cell_index(expr->lhs, depth + 1);
    const int64_t rhs = reduction_cell_index(expr->rhs, depth + 1);
    if (lhs < 0 || rhs < 0)
      return -1;
    const int64_t value =
        expr->op_type == BinaryOpType::add ? lhs + rhs : lhs * rhs;
    return value <= INT32_MAX ? static_cast<int>(value) : -1;
  }

  static int flat_reduction_cell(Stmt *dest) {
    auto *ptr = dest->as<GetChStmt>()->input_ptr->cast<SNodeLookupStmt>();
    if (!ptr || ptr->snode->type != SNodeType::dense ||
        ptr->snode->parent->type != SNodeType::root || !ptr->input_index)
      return -1;
    const int index = reduction_cell_index(ptr->input_index);
    return index >= 0 && index < ptr->snode->num_cells_per_container ? index : -1;
  }

  struct IntegerReduction {
    AtomicOpStmt *update;
    spirv::PhiValue accumulator{};
    spirv::Value partial{};
    spirv::Value mask{};
    spirv::Value guarded_input{};
    bool guard_input{false};
    std::unordered_set<Stmt *> address;
  };

  // Keep source order for deterministic phi emission. Index both the atomic
  // and its optional guard so checking and lowering many targets stays linear.
  struct IntegerReductionPlan {
    int grid{kMaxNumThreadsGridStrideLoop};
    std::vector<IntegerReduction> slots;
    std::unordered_map<Stmt *, size_t> sites;
    std::unordered_map<const SNode *, std::unordered_set<int>> outputs;
    std::unordered_set<size_t> temporary_offsets;

    IntegerReduction *find(Stmt *site) {
      auto it = sites.find(site);
      return it == sites.end() ? nullptr : &slots[it->second];
    }
  };

  // Fast lowering of a comparison can use a private boolean slot and an
  // if-statement. Check both arms without speculating their loads or stores.
  static bool isolated_reduction_body(
      const Block *body,
      const IntegerReductionPlan &reductions) {
    if (!body)
      return true;
    const auto private_scalar = [](Stmt *ptr) {
      auto *slot = ptr->cast<AllocaStmt>();
      return slot && !slot->is_shared &&
             slot->ret_type.ptr_removed()->is<PrimitiveType>();
    };
    for (const auto &owned : body->statements) {
      auto *item = owned.get();
      // Also check the operands of each admitted update. A second atomic
      // consuming the first one's old value is not an independent reduction.
      for (int i = 0; i < item->num_operands(); ++i) {
        auto *value = item->operand(i);
        if (value && value->is<AtomicOpStmt>())
          return false;
      }
      if (item->is<AtomicOpStmt>()) {
        if (!reductions.sites.count(item))
          return false;
        continue;
      }

      if (auto *load = item->cast<GlobalLoadStmt>()) {
        auto *src = dense_reduction_place(load->src);
        if (!src || reductions.outputs.count(src))
          return false;
      } else if (auto *lookup = item->cast<SNodeLookupStmt>()) {
        if (!lookup->snode->is_path_all_dense)
          return false;
      } else if (auto *arg = item->cast<ArgLoadStmt>()) {
        if (arg->is_ptr || !arg->create_load || arg->arg_depth != 0 ||
            !arg->ret_type->is<PrimitiveType>())
          return false;
      } else if (auto *branch = item->cast<IfStmt>()) {
        if (!isolated_reduction_body(branch->true_statements.get(), reductions) ||
            !isolated_reduction_body(branch->false_statements.get(), reductions))
          return false;
      } else if (item->is<AllocaStmt>()) {
        if (!private_scalar(item))
          return false;
      } else if (auto *read = item->cast<LocalLoadStmt>()) {
        if (!private_scalar(read->src))
          return false;
      } else if (auto *write = item->cast<LocalStoreStmt>()) {
        if (!private_scalar(write->dest))
          return false;
      } else if (!item->is<ConstStmt>() && !item->is<LoopIndexStmt>() &&
                 !item->is<GetRootStmt>() && !item->is<GetChStmt>() &&
                 !item->is<GlobalTemporaryStmt>() && !item->is<LinearizeStmt>() &&
                 !item->is<UnaryOpStmt>() && !item->is<BinaryOpStmt>() &&
                 !item->is<TernaryOpStmt>()) {
        return false;
      }
    }
    return true;
  }

  // Only a single terminal update may leave its branch. The full effect
  // check still applies to every statement computing the contribution.
  static AtomicOpStmt *predicated_reduction(IfStmt *branch) {
    if (!branch->true_statements ||
        (branch->false_statements && !branch->false_statements->statements.empty()))
      return nullptr;
    auto &arm = branch->true_statements->statements;
    return arm.empty() ? nullptr : arm.back()->cast<AtomicOpStmt>();
  }

  static bool address_materialization(Stmt *item) {
    return item->is<ConstStmt>() || item->is<GetRootStmt>() ||
           item->is<GetChStmt>() || item->is<SNodeLookupStmt>() ||
           item->is<GlobalTemporaryStmt>();
  }

  static bool plan_guarded_input(IntegerReduction &r, Block *arm) {
    for (auto &item : arm->statements) {
      if (item->is_container_statement())
        return false;
      if (item.get() != r.update && !address_materialization(item.get()))
        r.guard_input = true;
    }
    if (!r.guard_input)
      return true;

    // Only materialize the proven destination on both paths. In particular,
    // do not evaluate a possibly out-of-bounds source or a division unless
    // the original predicate holds.
    std::vector<Stmt *> pending{r.update->dest};
    while (!pending.empty()) {
      auto *item = pending.back();
      pending.pop_back();
      if (!item || item->parent != arm || !r.address.insert(item).second)
        continue;
      if (!address_materialization(item))
        return false;
      for (int i = 0; i < item->num_operands(); ++i)
        pending.push_back(item->operand(i));
    }
    return true;
  }

  static bool add_integer_reduction(AtomicOpStmt *update,
                                    IfStmt *guard,
                                    IntegerReductionPlan &reductions) {
    if (update->is_reduction)
      return false;
    auto dt = update->dest->element_type().ptr_removed();
    if (dt != PrimitiveType::i32 && dt != PrimitiveType::u32)
      return false;
    if (auto *slot = update->dest->cast<GlobalTemporaryStmt>()) {
      if (slot->offset % 4 != 0 ||
          !reductions.temporary_offsets.insert(slot->offset).second)
        return false;
    } else {
      auto *output = dense_reduction_place(update->dest);
      if (!output ||
          (!output->is_scalar() && !constant_dense_address(update->dest)))
        return false;
      // Each independent constant cell may have a different operator. A
      // read of any cell of this place still disqualifies the whole task.
      const int index = output->is_scalar() ? -1 : flat_reduction_cell(update->dest);
      auto &cells = reductions.outputs[output];
      if ((!cells.empty() && index < 0) || cells.count(-1) ||
          !cells.insert(index).second)
        return false;
    }
    switch (update->op_type) {
      case AtomicOpType::add:
      case AtomicOpType::sub:
      case AtomicOpType::min:
      case AtomicOpType::max:
      case AtomicOpType::bit_and:
      case AtomicOpType::bit_or:
      case AtomicOpType::bit_xor:
        break;
      default:
        return false;
    }
    const auto index = reductions.slots.size();
    reductions.sites.emplace(update, index);
    if (guard)
      reductions.sites.emplace(guard, index);
    reductions.slots.push_back({update});
    return !guard || plan_guarded_input(reductions.slots.back(),
                                        guard->true_statements.get());
  }

  // Require four visits per lane on average for a static range. Dynamic
  // zero-based ranges already use the capped grid and keep their launch.
  IntegerReductionPlan find_integer_reductions(
      const OffloadedStmt *task) const {
    if (arch_ != Arch::vulkan || !task->const_begin || task->begin_stmt ||
        task->begin_value < 0 ||
        task->one_to_one || task->host_block_dim || task->block_dim < 32 ||
        task->reversed || task->is_bit_vectorized || task->external_shared_staged ||
        task->tls_prologue || task->tls_epilogue || task->bls_prologue ||
        task->bls_epilogue || task->mesh_prologue)
      return {};
    IntegerReductionPlan reductions;
    if (task->const_end) {
      const int64_t count = int64_t(task->end_value) - task->begin_value;
      reductions.grid = integer_reduction_grid(
          count, task->block_dim, compute_units_, subgroup_size_);
      if (task->end_stmt || task->end_value > INT32_MAX / 2 ||
          count < 4 * reductions.grid)
        return {};
    } else if (task->begin_value != 0) {
      return {};
    }

    for (const auto &owned : task->body->statements) {
      auto *branch = owned->cast<IfStmt>();
      auto *atomic = branch ? predicated_reduction(branch)
                            : owned->cast<AtomicOpStmt>();
      if (atomic && !add_integer_reduction(atomic, branch, reductions))
        return {};
    }
    if (!reductions.slots.empty() &&
        !isolated_reduction_body(task->body.get(), reductions))
      return {};
    return reductions;
  }

  spirv::Value combine_integer(AtomicOpType op,
                               const spirv::Value &acc,
                               spirv::Value data) {
    switch (op) {
      // For subtraction, sum the operands modulo 2^32 and subtract once.
      case AtomicOpType::add:
      case AtomicOpType::sub:
        return ir_->add(acc, data);
      case AtomicOpType::min:
        return ir_->select(ir_->lt(data, acc), data, acc);
      case AtomicOpType::max:
        return ir_->select(ir_->lt(acc, data), data, acc);
      case AtomicOpType::bit_and:
        return ir_->make_value(spv::OpBitwiseAnd, data.stype, acc, data);
      case AtomicOpType::bit_or:
        return ir_->make_value(spv::OpBitwiseOr, data.stype, acc, data);
      case AtomicOpType::bit_xor:
        return ir_->make_value(spv::OpBitwiseXor, data.stype, acc, data);
      default:
        TI_NOT_IMPLEMENTED
    }
  }

  bool can_group_scalar_minmax(AtomicOpStmt *stmt) {
    // The size floor keeps short kernels on the original path. Only consider
    // statically large dense launches that would otherwise use software CAS.
    constexpr int64_t min_iterations = 65536;
    if (arch_ != Arch::vulkan ||
        task_ir_->task_type != OffloadedTaskType::range_for ||
        !task_ir_->const_begin || !task_ir_->const_end ||
        int64_t(task_ir_->end_value) - task_ir_->begin_value < min_iterations ||
        task_attribs_.advisory_num_threads_per_group < 32 ||
        !caps_->get(DeviceCapability::spirv_has_subgroup_arithmetic) ||
        !caps_->get(DeviceCapability::spirv_has_subgroup_basic) ||
        caps_->get(DeviceCapability::spirv_version) < 0x10300 ||
        stmt->parent != task_ir_->body.get())
      return false;
    auto *dest = stmt->dest->cast<GetChStmt>();
    if (!dest || !dest->output_snode->is_scalar())
      return false;

    if (!scalar_reduction_checked_) {
      scalar_reduction_checked_ = true;
      // Check nested control flow too. It may compute the input locally, but
      // it must not observe the destination or the old value of the atomic.
      const bool interferes = irpass::analysis::any_statement(
          task_ir_->body.get(), [&](Stmt *item) {
            if (item == stmt)
              return false;
            if (item->is<AtomicOpStmt>() || item->is<FuncCallStmt>() ||
                item->is<ExternalFuncCallStmt>())
              return true;
            for (int i = 0; i < item->num_operands(); ++i) {
              auto *operand = item->operand(i);
              auto *field = operand ? operand->cast<GetChStmt>() : nullptr;
              if (operand == stmt ||
                  (field && field->output_snode == dest->output_snode))
                return true;
            }
            return false;
          });
      if (interferes)
        return false;
      scalar_reduction_ = stmt;
    }
    return scalar_reduction_ == stmt;
  }

  void visit(AtomicOpStmt *stmt) override {
    // G9.4: AtomicOpStmt on a bit-pointer (quant_array / bit_struct member)
    // is dispatched to a dedicated CAS-loop helper.  The generic atomic
    // path below assumes a primitive-typed destination and would mis-handle
    // the QuantInt / QuantFixed `dest->element_type()`.
    if (auto *pt = stmt->dest->ret_type->as<PointerType>();
        pt && pt->is_bit_pointer()) {
      mark_pointer_access(stmt->dest, BufferBind::kAccessReadWrite);
      emit_bit_pointer_atomic_add(stmt);
      return;
    }
    const auto dt = stmt->dest->element_type().ptr_removed();

    auto *reduction = integer_reductions_.find(stmt);
    spirv::Value data = reduction && reduction->guard_input
                            ? reduction->guarded_input
                            : ir_->query_value(stmt->val->raw_name());
    spirv::Value val;
    bool use_subgroup_reduction = false;

    if (stmt->is_reduction &&
        caps_->get(DeviceCapability::spirv_has_subgroup_arithmetic)) {
      spv::Op atomic_op = spv::OpNop;
      bool negation = false;
      if (is_integral(dt)) {
        if (stmt->op_type == AtomicOpType::add) {
          atomic_op = spv::OpGroupIAdd;
        } else if (stmt->op_type == AtomicOpType::sub) {
          atomic_op = spv::OpGroupIAdd;
          negation = true;
        } else if (stmt->op_type == AtomicOpType::min) {
          atomic_op = is_signed(dt) ? spv::OpGroupSMin : spv::OpGroupUMin;
        } else if (stmt->op_type == AtomicOpType::max) {
          atomic_op = is_signed(dt) ? spv::OpGroupSMax : spv::OpGroupUMax;
        }
      } else if (is_real(dt)) {
        if (stmt->op_type == AtomicOpType::add) {
          atomic_op = spv::OpGroupFAdd;
        } else if (stmt->op_type == AtomicOpType::sub) {
          atomic_op = spv::OpGroupFAdd;
          negation = true;
        } else if (stmt->op_type == AtomicOpType::min) {
          atomic_op = spv::OpGroupFMin;
        } else if (stmt->op_type == AtomicOpType::max) {
          atomic_op = spv::OpGroupFMax;
        }
      }

      if (atomic_op != spv::OpNop) {
        spirv::Value scope_subgroup =
            ir_->int_immediate_number(ir_->i32_type(), 3);
        spirv::Value operation_reduce = ir_->const_i32_zero_;
        if (negation) {
          if (is_integral(dt)) {
            data = ir_->make_value(spv::OpSNegate, data.stype, data);
          } else {
            data = ir_->make_value(spv::OpFNegate, data.stype, data);
          }
        }
        data = ir_->make_value(atomic_op, ir_->get_primitive_type(dt),
                               scope_subgroup, operation_reduce, data);
        val = data;
        use_subgroup_reduction = true;
      }
    }

    spirv::Label then_label;
    spirv::Label merge_label;

    if (use_subgroup_reduction) {
      spirv::Value subgroup_id = ir_->get_subgroup_invocation_id();
      spirv::Value cond = ir_->make_value(spv::OpIEqual, ir_->bool_type(),
                                          subgroup_id, ir_->const_i32_zero_);

      then_label = ir_->new_label();
      merge_label = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, merge_label,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, cond, then_label, merge_label);
      ir_->start_label(then_label);
    }

    spirv::Value addr_ptr;
    spirv::Value dest_val = ir_->query_value(stmt->dest->raw_name());
    // Shared arrays have already created an accesschain, use it directly.
    const bool dest_is_ptr = dest_val.stype.flag == TypeKind::kPtr;

    const bool use_native_float_atomic =
        is_real(dt) &&
        has_native_float_atomic(stmt->op_type, dt,
                                shared_allocation(stmt->dest) ||
                                    stmt->dest->is<DynamicSharedPtrStmt>()) &&
        !uses_shared_cas_storage(stmt->dest);

    TI_ERROR_IF(
        dt->is_primitive(PrimitiveTypeID::f16) &&
            !use_native_float_atomic,
        "Vulkan f16 atomic {} is unsupported on this device; f16 has no "
        "valid integer CAS fallback and requires the matching native Vulkan "
        "atomic-float feature.",
        atomic_op_type_name(stmt->op_type));

    const bool use_cas = (is_real(dt) && !use_native_float_atomic) ||
                         stmt->op_type == AtomicOpType::mul;
    const auto *place = mark_pointer_access(
        stmt->dest, BufferBind::kAccessReadWrite, /*scalar_access=*/true,
        arch_ == Arch::vulkan && !dest_is_ptr && !use_cas);
    if (dest_is_ptr) {
      addr_ptr = dest_val;
    } else {
      const auto storage_type = use_cas ? ir_->get_taichi_uint_type(dt) : dt;
      addr_ptr = at_buffer(stmt->dest, storage_type, dest_val, place);
    }

    if (!use_native_float_atomic && !use_subgroup_reduction &&
        dt == PrimitiveType::f32 &&
        (stmt->op_type == AtomicOpType::min ||
         stmt->op_type == AtomicOpType::max) &&
        can_group_scalar_minmax(stmt)) {
      ir_->subgroup_atomic_float_minmax(stmt->op_type, addr_ptr, data);
      return;  // The analysis proved the old value is unused.
    }

    auto ret_type = ir_->get_primitive_type(dt);

    if (is_real(dt)) {
      spv::Op atomic_fp_op = spv::OpNop;
      if (stmt->op_type == AtomicOpType::add ||
          stmt->op_type == AtomicOpType::sub) {
        atomic_fp_op = spv::OpAtomicFAddEXT;
        if (stmt->op_type == AtomicOpType::sub) {
          data = ir_->make_value(spv::OpFNegate, data.stype, data);
        }
      } else if (stmt->op_type == AtomicOpType::min) {
        atomic_fp_op = spv::OpAtomicFMinEXT;
      } else if (stmt->op_type == AtomicOpType::max) {
        atomic_fp_op = spv::OpAtomicFMaxEXT;
      }

      if (use_native_float_atomic) {
        val =
            ir_->make_value(atomic_fp_op, ir_->get_primitive_type(dt), addr_ptr,
                            /*scope=*/ir_->const_i32_one_,
                            /*semantics=*/ir_->const_i32_zero_, data);
      } else {
        val = ir_->float_atomic(stmt->op_type, addr_ptr, data, dt);
      }
    } else if (is_integral(dt)) {
      bool use_native_atomics = false;
      spv::Op op;
      if (stmt->op_type == AtomicOpType::add) {
        op = spv::OpAtomicIAdd;
        use_native_atomics = true;
      } else if (stmt->op_type == AtomicOpType::sub) {
        op = spv::OpAtomicISub;
        use_native_atomics = true;
      } else if (stmt->op_type == AtomicOpType::mul) {
        val = ir_->integer_atomic(stmt->op_type, addr_ptr, data, dt);
        use_native_atomics = false;
      } else if (stmt->op_type == AtomicOpType::min) {
        op = is_signed(dt) ? spv::OpAtomicSMin : spv::OpAtomicUMin;
        use_native_atomics = true;
      } else if (stmt->op_type == AtomicOpType::max) {
        op = is_signed(dt) ? spv::OpAtomicSMax : spv::OpAtomicUMax;
        use_native_atomics = true;
      } else if (stmt->op_type == AtomicOpType::bit_or) {
        op = spv::OpAtomicOr;
        use_native_atomics = true;
      } else if (stmt->op_type == AtomicOpType::bit_and) {
        op = spv::OpAtomicAnd;
        use_native_atomics = true;
      } else if (stmt->op_type == AtomicOpType::bit_xor) {
        op = spv::OpAtomicXor;
        use_native_atomics = true;
      } else {
        TI_NOT_IMPLEMENTED
      }

      if (use_native_atomics) {
        if (data_type_bits(dt) == 64) {
          ir_->require_int64_atomics(
              addr_ptr.stype.storage_class == spv::StorageClassWorkgroup);
        }
        auto uint_type = ir_->get_primitive_uint_type(dt);

        if (data.stype.id != addr_ptr.stype.element_type_id) {
          data = ir_->make_value(spv::OpBitcast, ret_type, data);
        }

        spirv::Label done;
        if (reduction) {
          // Only the last visit publishes. Retain the original pointer,
          // barrier, device scope and atomic opcode on that path.
          auto &r = *reduction;
          r.partial = combine_integer(stmt->op_type, r.accumulator, data);
          if (r.mask.id) {
            // A false final predicate must still publish earlier visits.
            r.partial = ir_->select(r.mask, r.partial, r.accumulator);
          }
          data = r.partial;
          auto update = ir_->new_label();
          done = ir_->new_label();
          ir_->make_inst(spv::OpSelectionMerge, done,
                         spv::SelectionControlMaskNone);
          ir_->make_inst(spv::OpBranchConditional, integer_last_, update, done);
          ir_->start_label(update);
        }
        // Semantics = (UniformMemory 0x40) | (AcquireRelease 0x8)
        ir_->make_inst(
            spv::OpMemoryBarrier, ir_->const_i32_one_,
            ir_->uint_immediate_number(
                ir_->u32_type(), spv::MemorySemanticsAcquireReleaseMask |
                                     spv::MemorySemanticsUniformMemoryMask));
        val = ir_->make_value(op, ret_type, addr_ptr,
                              /*scope=*/ir_->const_i32_one_,
                              /*semantics=*/ir_->const_i32_zero_, data);
        if (reduction) {
          ir_->make_inst(spv::OpBranch, done);
          ir_->start_label(done);
          return;
        }

        if (val.stype.id != ret_type.id) {
          val = ir_->make_value(spv::OpBitcast, ret_type, val);
        }
      }
    } else {
      TI_NOT_IMPLEMENTED
    }

    if (use_subgroup_reduction) {
      ir_->make_inst(spv::OpBranch, merge_label);
      ir_->start_label(merge_label);
    }

    ir_->register_value(stmt->raw_name(), val);
  }

  // The first comparison of a short-circuit chain in fast IR can still be
  // guarded by a freshly stored "true". Require an adjacent store/load pair
  // on the very same private boolean. A later link can depend on its input.
  static bool initial_comparison_guard(IfStmt *branch) {
    auto *read = branch->cond->cast<LocalLoadStmt>();
    if (!read || !branch->true_statements ||
        (branch->false_statements && !branch->false_statements->statements.empty()))
      return false;
    auto *slot = read->src->cast<AllocaStmt>();
    if (!slot || slot->is_shared || read->ret_type != PrimitiveType::u1)
      return false;
    auto *block = branch->parent;
    const int pos = block->locate(branch);
    if (pos < 2 || block->statements[pos - 1].get() != read)
      return false;
    auto *write = block->statements[pos - 2]->cast<LocalStoreStmt>();
    if (!write || write->dest != slot)
      return false;
    auto *initial = write->val->cast<ConstStmt>();
    return initial && initial->ret_type == PrimitiveType::u1 &&
           initial->val.val_uint() != 0;
  }

  void emit_guarded_input(IntegerReduction &r, Block *arm) {
    for (auto &item : arm->statements) {
      if (r.address.count(item.get()))
        item->accept(this);
    }
    auto entry = ir_->current_label();
    auto taken = ir_->new_label();
    auto merge = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, r.mask, taken, merge);
    ir_->start_label(taken);
    for (auto &item : arm->statements) {
      if (item.get() != r.update && !r.address.count(item.get()))
        item->accept(this);
    }
    auto value = ir_->query_value(r.update->val->raw_name());
    auto exit = ir_->current_label();
    ir_->make_inst(spv::OpBranch, merge);
    ir_->start_label(merge);
    auto input = ir_->make_phi(value.stype, 2);
    // The masked combine keeps the old partial on the untaken edge, even
    // for operators whose identity is not zero.
    input.set_incoming(0, ir_->get_zero(value.stype), entry);
    input.set_incoming(1, value, exit);
    r.guarded_input = input;
    r.update->accept(this);
  }

  void visit(IfStmt *if_stmt) override {
    spirv::Value cond_v = ir_->cast(
        ir_->bool_type(), ir_->query_value(if_stmt->cond->raw_name()));
    if (auto *r = integer_reductions_.find(if_stmt)) {
      r->mask = cond_v;
      if (r->guard_input)
        emit_guarded_input(*r, if_stmt->true_statements.get());
      else
        if_stmt->true_statements->accept(this);
      return;
    }
    if (!integer_reductions_.slots.empty() && initial_comparison_guard(if_stmt)) {
      if_stmt->true_statements->accept(this);
      return;
    }
    // A branch which only assigns already available values to private scalar
    // slots needs no control-flow diamond. In particular, nested diamonds for
    // these assignments can crash the NVIDIA pipeline compiler when a loop
    // also carries a mutable local index. Emit predicated stores directly,
    // without depending on optional SSARewrite/IfConversion optimization.
    // Do not speculate loads, arithmetic, atomics, or shared-memory writes.
    auto private_assignments = [](const Block *block) {
      if (!block) {
        return true;
      }
      for (const auto &stmt : block->statements) {
        if (stmt->is<ConstStmt>()) {
          continue;
        }
        auto *store = stmt->cast<LocalStoreStmt>();
        auto *slot = store ? store->dest->cast<AllocaStmt>() : nullptr;
        if (!slot || slot->is_shared ||
            !slot->ret_type.ptr_removed()->is<PrimitiveType>()) {
          return false;
        }
      }
      return true;
    };
    if (private_assignments(if_stmt->true_statements.get()) &&
        private_assignments(if_stmt->false_statements.get())) {
      auto emit = [&](Block *block, bool true_branch) {
        if (!block) {
          return;
        }
        for (const auto &stmt : block->statements) {
          if (stmt->is<ConstStmt>()) {
            stmt->accept(this);
            continue;
          }
          auto *store = stmt->as<LocalStoreStmt>();
          // A promoted slot written below its declaration is confined to
          // this arm by ShaderBodyPlan. These arms contain no loads, so
          // the store is dead and the slot has no SPIR-V pointer.
          if (compact_aot_ && local_values_.count(store->dest)) {
            continue;
          }
          auto ptr = ir_->query_value(store->dest->raw_name());
          auto value = ir_->query_value(store->val->raw_name());
          auto old = ir_->load_variable(ptr, value.stype);
          ir_->store_variable(ptr, true_branch ? ir_->select(cond_v, value, old)
                                              : ir_->select(cond_v, old, value));
        }
      };
      emit(if_stmt->true_statements.get(), true);
      emit(if_stmt->false_statements.get(), false);
      return;
    }
    spirv::Value cond =
        ir_->ne(cond_v, ir_->cast(ir_->bool_type(), ir_->const_i32_zero_));
    spirv::Label then_label = ir_->new_label();
    spirv::Label merge_label = ir_->new_label();
    spirv::Label else_label = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, merge_label,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, cond, then_label, else_label);
    // then block
    ir_->start_label(then_label);
    if (if_stmt->true_statements) {
      if_stmt->true_statements->accept(this);
    }
    finish_block(merge_label);
    // else block
    ir_->start_label(else_label);
    if (if_stmt->false_statements) {
      if_stmt->false_statements->accept(this);
    }
    finish_block(merge_label);
    // merge label
    ir_->start_label(merge_label);
  }

  // Unlike a leaf search, continuation liveness includes operands of
  // container statements, notably guards and range bounds.
  static void walk_scope(IRNode *root, const std::function<void(Stmt *)> &apply) {
    struct Walker : BasicStmtVisitor {
      const std::function<void(Stmt *)> &apply;
      explicit Walker(const std::function<void(Stmt *)> &f) : apply(f) {
        invoke_default_visitor = true;
      }
      using BasicStmtVisitor::visit;
      void preprocess_container_stmt(Stmt *s) override {
        apply(s);
      }
      void visit(Stmt *s) override {
        apply(s);
      }
    } walker(apply);
    root->accept(&walker);
  }

  // A branch out of a nested SPIR-V loop must first reach its own merge.
  // After a push or pop, propagate the transfer outwards one loop at a time.
  void transfer_frame() {
    ir_->make_inst(spv::OpBranch, merge_label_stack_.empty()
                                      ? tail_loop_->again
                                      : current_merge_label());
  }

  void finish_serial_loop() {
    if (!tail_loop_ || !tail_loop_->stack)
      return;
    const auto &stack = *tail_loop_->stack;
    auto changed = ir_->ne(ir_->load_variable(stack.depth, ir_->i32_type()),
                           stack.entry_depth);
    auto transfer = ir_->new_label(), next = ir_->new_label();
    ir_->make_inst(spv::OpSelectionMerge, next, spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, changed, transfer, next);
    ir_->start_label(transfer);
    transfer_frame();
    ir_->start_label(next);
  }

  Value first_iteration(spirv::Label initial, spirv::Label again) {
    auto first = ir_->make_phi(ir_->i32_type(), 2);
    first.set_incoming(0, ir_->const_i32_one_, initial);
    first.set_incoming(1, ir_->const_i32_zero_, again);
    return first;
  }

  // The first iteration resumes after the call. Later iterations start
  // at the normal loop header, including any break/continue or side effects.
  void emit_loop_body(Block *body,
                      Value first,
                      const std::function<void()> &resume) {
    if (!resume) {
      body->accept(this);
      return;
    }
    auto partial = ir_->new_label(), full = ir_->new_label();
    auto merge = ir_->new_label();
    auto condition = ir_->ne(first, ir_->const_i32_zero_);
    ir_->make_inst(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, condition, partial, full);
    ir_->start_label(partial);
    resume();
    finish_block(merge);
    // Both arms lower the same IR names. Clear only the nested scope,
    // retaining the loop index and all dominating values of the caller.
    walk_scope(body, [&](Stmt *s) {
      ir_->forget_statement_value(s->raw_name());
    });
    ir_->start_label(full);
    body->accept(this);
    finish_block(merge);
    ir_->start_label(merge);
  }

  void visit(RangeForStmt *for_stmt) override {
    emit_range_loop(for_stmt, {});
  }

  void emit_range_loop(RangeForStmt *for_stmt,
                       const std::function<void()> &resume) {
    auto loop_var_name = for_stmt->raw_name();
    // Must get init label after making value(to make sure they are correct)
    spirv::Label init_label = ir_->current_label();
    spirv::Label head_label = ir_->new_label();
    spirv::Label body_label = ir_->new_label();
    spirv::Label continue_label = ir_->new_label();
    spirv::Label merge_label = ir_->new_label();

    spirv::Value begin_ = ir_->query_value(for_stmt->begin->raw_name());
    spirv::Value end_ = ir_->query_value(for_stmt->end->raw_name());
    spirv::Value init_value;
    spirv::Value extent_value;
    if (!for_stmt->reversed) {
      init_value = begin_;
      extent_value = end_;
    } else {
      // reversed for loop
      init_value = ir_->sub(end_, ir_->const_i32_one_);
      extent_value = begin_;
    }
    if (resume) {
      init_value = ir_->query_value(loop_var_name);
      ir_->forget_statement_value(loop_var_name);
    }
    ir_->make_inst(spv::OpBranch, head_label);

    // Loop head
    ir_->start_label(head_label);
    auto first = resume ? first_iteration(init_label, continue_label) : Value{};
    spirv::PhiValue loop_var = ir_->make_phi(init_value.stype, 2);
    loop_var.set_incoming(0, init_value, init_label);
    spirv::Value loop_cond;
    if (!for_stmt->reversed) {
      loop_cond = ir_->lt(loop_var, extent_value);
    } else {
      loop_cond = ir_->ge(loop_var, extent_value);
    }
    ir_->make_inst(spv::OpLoopMerge, merge_label, continue_label,
                   spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, loop_cond, body_label,
                   merge_label);

    // loop body
    ir_->start_label(body_label);
    push_loop_control_labels(continue_label, merge_label);
    ir_->register_value(loop_var_name, spirv::Value(loop_var));
    emit_loop_body(for_stmt->body.get(), first, resume);
    pop_loop_control_labels();
    finish_block(continue_label);

    // loop continue
    ir_->start_label(continue_label);
    spirv::Value next_value;
    if (!for_stmt->reversed) {
      next_value = ir_->add(loop_var, ir_->const_i32_one_);
    } else {
      next_value = ir_->sub(loop_var, ir_->const_i32_one_);
    }
    loop_var.set_incoming(1, next_value, ir_->current_label());
    ir_->make_inst(spv::OpBranch, head_label);
    // loop merge
    ir_->start_label(merge_label);
    finish_serial_loop();
  }

  void visit(WhileStmt *stmt) override {
    emit_while_loop(stmt, {});
  }

  void emit_while_loop(WhileStmt *stmt, const std::function<void()> &resume) {
    auto initial = ir_->current_label();
    spirv::Label head_label = ir_->new_label();
    spirv::Label body_label = ir_->new_label();
    spirv::Label continue_label = ir_->new_label();
    spirv::Label merge_label = ir_->new_label();
    ir_->make_inst(spv::OpBranch, head_label);

    // Loop head
    ir_->start_label(head_label);
    auto first = resume ? first_iteration(initial, continue_label) : Value{};
    ir_->make_inst(spv::OpLoopMerge, merge_label, continue_label,
                   spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranch, body_label);

    // loop body
    ir_->start_label(body_label);
    push_loop_control_labels(continue_label, merge_label);
    emit_loop_body(stmt->body.get(), first, resume);
    pop_loop_control_labels();
    finish_block(continue_label);

    // loop continue
    ir_->start_label(continue_label);
    ir_->make_inst(spv::OpBranch, head_label);

    // loop merge
    ir_->start_label(merge_label);
    finish_serial_loop();
  }

  void visit(WhileControlStmt *stmt) override {
    spirv::Value cond_v =
        ir_->cast(ir_->bool_type(), ir_->query_value(stmt->cond->raw_name()));
    spirv::Value cond =
        ir_->eq(cond_v, ir_->cast(ir_->bool_type(), ir_->const_i32_zero_));
    spirv::Label then_label = ir_->new_label();
    spirv::Label merge_label = ir_->new_label();

    ir_->make_inst(spv::OpSelectionMerge, merge_label,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, cond, then_label, merge_label);
    ir_->start_label(then_label);
    ir_->make_inst(spv::OpBranch, current_merge_label());  // break;
    ir_->start_label(merge_label);
  }

  void visit(ContinueStmt *stmt) override {
    auto stmt_in_off_for = [stmt]() {
      TI_ASSERT(stmt->scope != nullptr);
      if (auto *offl = stmt->scope->cast<OffloadedStmt>(); offl) {
        TI_ASSERT(offl->task_type == OffloadedStmt::TaskType::range_for ||
                  offl->task_type == OffloadedStmt::TaskType::struct_for);
        return true;
      }
      return false;
    };
    if (stmt_in_off_for()) {
      // Return means end THIS main loop and start next loop, not exit kernel
      ir_->make_inst(spv::OpBranch, return_label());
    } else {
      ir_->make_inst(spv::OpBranch, current_continue_label());
    }
    gen_label_ = true;
  }

  void visit(FuncCallStmt *stmt) override {
    const auto &layout = function_layouts_.at(stmt->func);
    std::vector<Value> arguments;
    for (size_t i = 0; i < stmt->args.size(); ++i) {
      if (!layout.descriptor_operands.count(i))
        arguments.push_back(ir_->query_value(stmt->args[i]->raw_name()));
    }
    const auto bindings = call_descriptors(stmt, layout, function_descriptors_);
    const auto &target = function_units_.at({stmt->func, bindings});
    if (target.cycle) {
      auto source = std::move(arguments);
      arguments.clear();
      for (const auto &t : target.cycle->types)
        arguments.push_back(ir_->get_zero(t));
      const auto &lanes = target.cycle->lanes.at(stmt->func);
      TI_ASSERT(source.size() == lanes.size());
      for (size_t i = 0; i < lanes.size(); ++i)
        arguments[lanes[i]] = source[i];
    }
    if (target.entry >= 0)
      arguments.push_back(ir_->int_immediate_number(ir_->i32_type(), target.entry));
    if (tail_loop_ && tail_loop_->symbol_id == target.symbol.id) {
      if (tail_loop_->stack) {
        if (target.entry < 0)
          arguments.push_back(ir_->const_i32_zero_);
        if (!tail_loop_->stack->tail_calls.count(stmt))
          suspend_call(stmt);
      }
      TI_ASSERT(arguments.size() == tail_loop_->slots.size());
      const auto &fold = tail_loop_->fold;
      if (auto it = fold.operands.find(stmt); it != fold.operands.end()) {
        auto type = ir_->i32_type();
        auto *arg = it->second->cast<ArgLoadStmt>();
        auto value = arg ? function_arguments_.at(arg->arg_id[0])
                         : ir_->int_immediate_number(
                               type, it->second->as<ConstStmt>()->val.val_int32());
        auto slot = tail_loop_->accumulator;
        ir_->store_variable(slot, ir_->make_value(
                                      fold.op, type, ir_->load_variable(slot, type), value));
      }
      if (fold.replay) {
        // Count calls, since an individual counter may wrap before the
        // other arguments reach their initial values.
        auto depth = ir_->load_variable(fold.replay->depth, ir_->i32_type());
        ir_->store_variable(fold.replay->depth,
                            ir_->add(depth, ir_->const_i32_one_));
      }
      // Evaluate all arguments first, including permutations such as f(b, a).
      for (size_t i = 0; i < arguments.size(); ++i)
        ir_->store_variable(tail_loop_->slots[i], arguments[i]);
      transfer_frame();
      gen_label_ = true;
      return;
    }
    if (!layout.shared_arrays.empty())
      bind_function_shared_arrays(stmt, layout);
    auto result = target.cycle && target.cycle->empty_result.id
                      ? target.cycle->empty_result.stype
                      : function_result_type(stmt->func);
    auto value = ir_->make_value(spv::OpFunctionCall, result, target.symbol, arguments);
    ir_->register_value(stmt->raw_name(),
                        unpack_result(target.cycle.get(), stmt->func, value));
  }

 private:
  // The callable ABI flattens matrices/structs into scalar parameters, just
  // like the frontend FuncCallStmt. Rebuild value aggregates inside the helper
  // so ArgLoad/GetElement retain their existing typed semantics.
  void flatten_function_types(DataType type, std::vector<SType> &types) {
    if (auto structure = type->cast<lang::StructType>()) {
      for (const auto &element : structure->elements())
        flatten_function_types(element.type, types);
    } else if (auto tensor = type->cast<TensorType>()) {
      for (int i = 0; i < tensor->get_num_elements(); ++i)
        flatten_function_types(tensor->get_element_type(), types);
    } else {
      TI_ASSERT(type->is<PrimitiveType>());
      types.push_back(ir_->value_type(type));
    }
  }

  Value compose_function_value(DataType type,
                               const std::vector<Value> &values,
                               size_t &index) {
    std::vector<Value> members;
    if (auto structure = type->cast<lang::StructType>()) {
      for (const auto &element : structure->elements())
        members.push_back(compose_function_value(element.type, values, index));
    } else if (auto tensor = type->cast<TensorType>()) {
      for (int i = 0; i < tensor->get_num_elements(); ++i)
        members.push_back(
            compose_function_value(tensor->get_element_type(), values, index));
    } else {
      return values.at(index++);
    }
    return ir_->make_value(spv::OpCompositeConstruct, ir_->value_type(type),
                           members);
  }

  // Values use ordinary OpFunctionParameter slots. A resource operand is a
  // declaration path in the enclosing task. The buffer address, offset and
  // shape remain part of the dispatch binding.
  using DescriptorPaths = std::map<int, std::vector<int>>;
  struct FunctionLayout {
    std::vector<SType> value_types;
    std::map<size_t, int> descriptor_operands;
    std::vector<Stmt *> texture_uses;
    std::vector<DynamicSharedArray> shared_arrays;
    size_t open_variants{0};
    size_t discovered_variants{0};
  };

  // A helper's argument offsets are local to its own ABI. Follow only direct
  // scalar captures through each call, retaining the existing checked extent
  // expression until it is relative to the immutable kernel argument image.
  void bind_function_shared_arrays(FuncCallStmt *call,
                                   const FunctionLayout &layout) {
    const auto *source = call->func->args_type;
    const auto *target = current_function_ ? current_function_->args_type
                                           : ctx_attribs_->args_type();
    std::map<uint64_t, uint64_t> offsets;
    size_t operand = 0;
    for (int i = 0; i < int(source->elements().size()); ++i) {
      const auto *type = source->elements()[i].type;
      if (layout.descriptor_operands.count(operand)) {
        ++operand;
      } else if (auto *structure = type->cast<lang::StructType>()) {
        operand += structure->get_flattened_num_elements();
      } else if (auto *tensor = type->cast<TensorType>()) {
        operand += tensor->get_num_elements();
      } else {
        auto *arg = call->args.at(operand++)->cast<ArgLoadStmt>();
        if (type == PrimitiveType::i32 && arg && !arg->is_ptr &&
            arg->create_load && arg->arg_depth == 0 && arg->arg_id.size() == 1 &&
            arg->ret_type == PrimitiveType::i32)
          offsets.emplace(source->get_element_offset({i}),
                          target->get_element_offset(arg->arg_id));
      }
    }
    auto rebind = [&](uint64_t &offset) {
      auto it = offsets.find(offset);
      TI_ERROR_IF(it == offsets.end(),
                  "Vulkan real_func SharedArray requires immutable scalar captures");
      offset = it->second;
    };
    auto &arrays = current_function_
                       ? function_layouts_.at(current_function_).shared_arrays
                       : task_attribs_.model_shared_arrays;
    for (auto array : layout.shared_arrays) {
      for (auto &extent : array.extents) {
        for (auto &offset : extent.offsets)
          rebind(offset);
        for (auto &node : extent.program)
          if (node.is_input())
            rebind(node.offset);
      }
      // One Workgroup variable per declaration in this shader. Every call
      // must agree on its size, including calls via different parents.
      auto existing = std::find_if(arrays.begin(), arrays.end(), [&](const auto &a) {
        return a.allocation_id == array.allocation_id;
      });
      if (existing == arrays.end())
        arrays.push_back(std::move(array));
      else
        TI_ERROR_IF(!(*existing == array),
                    "Conflicting real_func SharedArray bindings");
    }
  }

  SType function_result_type(const Function *function) {
    return function->rets.empty() ? ir_->void_type() : ir_->value_type(function->ret_type);
  }

  static std::vector<int> descriptor_path(const std::vector<int> &path,
                                          const DescriptorPaths &bindings) {
    auto found = bindings.find(path.front());
    if (found == bindings.end())
      return path;
    auto result = found->second;
    result.insert(result.end(), path.begin() + 1, path.end());
    return result;
  }

  static DescriptorPaths call_descriptors(FuncCallStmt *call,
                                          const FunctionLayout &layout,
                                          const DescriptorPaths &caller) {
    DescriptorPaths bindings;
    for (const auto &[operand, parameter] : layout.descriptor_operands) {
      auto *arg = call->args.at(operand);
      const auto &formal = call->func->parameter_list.at(parameter);
      ArgLoadStmt *origin = nullptr;
      if (formal.ptype == ParameterType::kNdarray) {
        origin = arg->cast<ArgLoadStmt>();
        TI_ERROR_IF(
            !irpass::analysis::whole_ndarray_argument(formal, origin),
            "SPIR-V array function arguments require matching whole ndarray bindings");
      } else if (formal.ptype == ParameterType::kAccelerationStructure) {
        auto *ptr = arg->cast<AccelerationStructurePtrStmt>();
        TI_ERROR_IF(!ptr, "Expected a bound acceleration structure");
        origin = ptr->arg_load_stmt->as<ArgLoadStmt>();
      } else {
        auto *ptr = arg->cast<TexturePtrStmt>();
        bool storage = formal.ptype == ParameterType::kRWTexture;
        TI_ERROR_IF(!ptr || ptr->collection_capacity || ptr->is_storage != storage ||
                        ptr->dimensions != formal.total_dim ||
                        (storage && (ptr->format != formal.format ||
                                     ptr->lod != formal.texture_lod)),
                    "Vulkan real_func requires a matching texture view");
        origin = ptr->arg_load_stmt->as<ArgLoadStmt>();
      }
      bindings.emplace(parameter, descriptor_path(origin->arg_id, caller));
    }
    return bindings;
  }

  // Restore each independent i32 step before executing the original
  // suffix, including the order of float operations, loads and writes.
  struct ReturnReplay {
    struct Step {
      size_t slot;
      spv::Op inverse;
      int32_t amount;
    };
    FuncCallStmt *call;
    std::vector<Step> steps;
    std::vector<Stmt *> suffix;
    Value depth, result;
  };

  static bool plan_return_replay(FuncCallStmt *call,
                                 const FunctionLayout &layout,
                                 ReturnReplay &plan) {
    auto *block = call->parent;
    if (block->parent_stmt() ||
        call->args.size() != call->func->parameter_list.size())
      return false;
    size_t slot = 0;
    for (size_t i = 0; i < call->args.size(); ++i) {
      if (layout.descriptor_operands.count(i))
        continue;  // The single-state component already proved fixed bindings.
      Stmt *source = call->args[i];
      if (auto *op = source->cast<BinaryOpStmt>()) {
        auto *step = op->rhs->cast<ConstStmt>();
        if (!step || op->is_bit_vectorized ||
            op->ret_type != PrimitiveType::i32 ||
            step->ret_type != PrimitiveType::i32 ||
            (op->op_type != BinaryOpType::sub &&
             op->op_type != BinaryOpType::add))
          return false;
        const auto amount = step->val.val_int32();
        if (!amount)
          return false;
        const auto inverse =
            op->op_type == BinaryOpType::sub ? spv::OpIAdd : spv::OpISub;
        plan.steps.push_back({slot, inverse, amount});
        source = op->lhs;
      }
      auto *arg = source->cast<ArgLoadStmt>();
      if (!arg || arg->is_ptr || !arg->create_load ||
          arg->arg_id.size() != 1 || arg->arg_id.front() != int(i))
        return false;
      ++slot;
    }
    if (plan.steps.empty())
      return false;

    // No local value or resource read from the descent may leak into a
    // restored frame. Only argument loads, constants and root addresses can
    // be rematerialized across the split.
    plan.call = call;
    std::unordered_set<Stmt *> available{call};
    for (size_t i = block->locate(call) + 1; i < block->size(); ++i) {
      auto *stmt = block->statements[i].get();
      if (stmt->is_container_statement() || stmt->is<DynamicSharedPtrStmt>() ||
          (stmt->is<AllocaStmt>() && stmt->as<AllocaStmt>()->is_shared))
        return false;
      for (int j = 0; j < stmt->num_operands(); ++j) {
        auto *input = stmt->operand(j);
        if (!input || !available.insert(input).second)
          continue;
        if (!input->is<ArgLoadStmt>() && !input->is<ConstStmt>() &&
            !input->is<GetRootStmt>())
          return false;
        plan.suffix.push_back(input);
      }
      plan.suffix.push_back(stmt);
      available.insert(stmt);
      if (stmt->is<ReturnStmt>())
        return true;
    }
    return call->func->rets.empty();  // Implicit void return.
  }

  struct ReturnFold {
    std::unique_ptr<ReturnReplay> replay;
    spv::Op op{spv::OpNop};
    std::unordered_map<FuncCallStmt *, Stmt *> operands;
  };

  // A recursive edge may forward its results through private temporaries or
  // combine one i32 result with an immutable scalar. All edges must use the
  // same associative operation. Never reorder floating point or memory effects.
  static bool returns_call_result(FuncCallStmt *call, ReturnFold &fold) {
    auto *block = call->parent;
    for (auto *parent = block->parent_stmt(); parent;
         parent = parent->parent->parent_stmt()) {
      if (!parent->is<IfStmt>())
        return false;  // Cannot branch out of an enclosing SPIR-V loop.
    }
    std::unordered_map<Stmt *, int> result;
    constexpr int combined = -1;
    auto *start = static_cast<Stmt *>(call);
    while (block) {
      for (size_t i = block->locate(start) + 1; i < block->size(); ++i) {
        auto *stmt = block->statements[i].get();
        if (auto *slot = stmt->cast<AllocaStmt>(); slot && !slot->is_shared)
          continue;
        if (auto *element = stmt->cast<GetElementStmt>()) {
          if (element->src != call || element->index.size() != 1)
            return false;
          result[stmt] = element->index[0];
        } else if (auto *load = stmt->cast<LocalLoadStmt>()) {
          if (!result.count(load->src))
            return false;
          result[stmt] = result.at(load->src);
        } else if (auto *store = stmt->cast<LocalStoreStmt>()) {
          auto *slot = store->dest->cast<AllocaStmt>();
          if (!slot || slot->is_shared || !result.count(store->val) ||
              slot->ret_type.ptr_removed() != store->val->ret_type)
            return false;
          result[slot] = result.at(store->val);
        } else if (auto *arg = stmt->cast<ArgLoadStmt>()) {
          if (arg->is_ptr || !arg->create_load)
            return false;
        } else if (auto *binary = stmt->cast<BinaryOpStmt>()) {
          if (call->func->rets.size() != 1 || binary->ret_type != PrimitiveType::i32 ||
              binary->is_bit_vectorized || fold.operands.count(call))
            return false;
          auto *value = binary->lhs;
          auto *other = binary->rhs;
          if (!result.count(value))
            std::swap(value, other);
          if (!result.count(value) || result.at(value) != 0 ||
              value->ret_type != PrimitiveType::i32 ||
              other->ret_type != PrimitiveType::i32)
            return false;
          auto *arg = other->cast<ArgLoadStmt>();
          if (!other->is<ConstStmt>() &&
              (!arg || arg->is_ptr || !arg->create_load || arg->arg_id.size() != 1))
            return false;
          spv::Op op;
          switch (binary->op_type) {
            case BinaryOpType::add:
              op = spv::OpIAdd;
              break;
            case BinaryOpType::mul:
              op = spv::OpIMul;
              break;
            case BinaryOpType::bit_xor:
              op = spv::OpBitwiseXor;
              break;
            default:
              return false;
          }
          if (fold.op != spv::OpNop && fold.op != op)
            return false;
          fold.op = op;
          fold.operands.emplace(call, other);
          result[stmt] = combined;
        } else if (auto *ret = stmt->cast<ReturnStmt>()) {
          if (ret->values.size() != call->func->rets.size())
            return false;
          for (size_t j = 0; j < ret->values.size(); ++j) {
            auto value = result.find(ret->values[j]);
            const int expected = fold.operands.count(call) ? combined : int(j);
            if (value == result.end() || value->second != expected)
              return false;
          }
          return true;
        } else if (!stmt->is<ConstStmt>()) {
          return false;
        }
      }
      // A branch can assign a private result returned by its parent block.
      start = block->parent_stmt();
      block = start ? start->parent : nullptr;
    }
    return call->func->rets.empty();
  }

  // Discover strongly connected components over actual descriptor variants.
  // Finished callees have a symbol. Only edges to still-open variants must
  // satisfy the recursive return proof.
  // A cycle has a single SPIR-V signature. Allocate one slot per occurrence
  // of each scalar type up to the maximum used by any member. Descriptors
  // remain paths into the original task and never occupy value slots.
  struct CycleLayout {
    std::vector<SType> types;
    std::map<Function *, std::vector<size_t>> lanes;
    std::map<uint32_t, uint32_t> results;
    Value empty_result;
  };

  std::shared_ptr<CycleLayout> cycle_layout(size_t first) {
    auto *root = pending_functions_[first]->first.first;
    const auto &parameters = function_layouts_.at(root).value_types;
    const auto result = function_result_type(root);
    bool inputs_differ = false, results_differ = false;
    for (size_t i = first + 1; i < pending_functions_.size(); ++i) {
      auto *fn = pending_functions_[i]->first.first;
      const auto &args = function_layouts_.at(fn).value_types;
      inputs_differ |= !std::equal(parameters.begin(), parameters.end(),
                                   args.begin(), args.end(),
                                   [](auto &a, auto &b) { return a.id == b.id; });
      results_differ |= function_result_type(fn).id != result.id;
    }
    if (!inputs_differ && !results_differ)
      return nullptr;
    auto layout = std::make_shared<CycleLayout>();
    std::map<std::pair<uint32_t, size_t>, size_t> slots;
    std::vector<SType> results;
    for (size_t i = first; i < pending_functions_.size(); ++i) {
      auto *fn = pending_functions_[i]->first.first;
      auto [it, fresh] = layout->lanes.try_emplace(fn);
      if (!fresh)
        continue;
      std::map<uint32_t, size_t> used;
      for (auto &type : function_layouts_.at(fn).value_types) {
        auto key = std::make_pair(type.id, used[type.id]++);
        auto [slot, added] = slots.try_emplace(key, layout->types.size());
        if (added)
          layout->types.push_back(type);
        it->second.push_back(slot->second);
      }
      if (results_differ && !fn->rets.empty()) {
        auto type = function_result_type(fn);
        if (layout->results.emplace(type.id, results.size()).second)
          results.push_back(type);
      }
    }
    // Only mixed result layouts need an envelope. The continuation already
    // identifies the callee, so there is no additional runtime tag.
    if (results_differ)
      layout->empty_result = ir_->zero_record(results);
    return layout;
  }

  Value unpack_result(const CycleLayout *layout, Function *callee, Value value) {
    if (!layout || !layout->empty_result.id || callee->rets.empty())
      return value;
    auto type = function_result_type(callee);
    return ir_->make_value(spv::OpCompositeExtract, type, value,
                           layout->results.at(type.id));
  }

  struct FunctionUnit {
    Value symbol;
    std::shared_ptr<CycleLayout> cycle;
    size_t position{0};
    int entry{-1};
    std::vector<FuncCallStmt *> recursive_edges;
  };
  using FunctionUnits =
      std::map<std::pair<Function *, DescriptorPaths>, FunctionUnit>;
  using PendingFunction = FunctionUnits::value_type;
  static constexpr size_t kFinished = std::numeric_limits<size_t>::max();

  size_t emit_function_units(IRNode *root, PendingFunction *owner = nullptr) {
    size_t low = kFinished;
    auto emit = [&](FuncCallStmt *call) {
      const auto link = emit_function_unit(call, owner);
      if (link != kFinished) {
        TI_ASSERT(owner);
        owner->second.recursive_edges.push_back(call);
        low = std::min(low, link);
      }
    };
    if (compact_aot_) {
      const auto &plan = body_plans_.at(root);
      for (auto *slot : plan.scalar_slots)
        local_values_.try_emplace(slot);
      for (auto *call : plan.calls)
        emit(call);
    } else {
      for (auto *stmt : irpass::analysis::gather_statements(
               root, [](Stmt *s) { return s->is<FuncCallStmt>(); }))
        emit(stmt->as<FuncCallStmt>());
    }
    return low;
  }

  // Vulkan shaders cannot contain a cyclic call graph. If a call cannot be
  // folded or replayed, suspend just the live part of its caller. A state is
  // either a function entry or the suffix starting after a particular call
  // with the caller's descriptor bindings. Private arrays belong to one lane.
  struct FrameColumn {
    SType type;
    Value storage;
  };
  struct Continuation {
    size_t owner;
    FuncCallStmt *call;
    std::vector<Stmt *> suffix;
    std::vector<Stmt *> live;
    std::vector<AllocaStmt *> fresh;
    std::vector<size_t> loops;
    std::set<int> arguments;
    std::vector<FrameColumn> saved;
    bool emitted{false};
  };
  struct CallStack {
    int capacity{0};  // Zero means the depth counter alone is sufficient.
    const CycleLayout *cycle{nullptr};
    Value depth, entry_depth, result;
    FrameColumn return_pc;
    std::map<uint32_t, std::vector<FrameColumn>> columns;
    std::map<Stmt *, SType> array_types;
    std::vector<Continuation> sites;
    std::unordered_set<FuncCallStmt *> tail_calls;
    size_t owner{0};
    size_t entries{0};
  };

  static Continuation plan_continuation(size_t owner, FuncCallStmt *call) {
    Continuation site{owner, call};
    std::unordered_set<Stmt *> available, used;
    // On resumption finish the branch we were in, then its enclosing
    // blocks. In particular, never evaluate a side-effecting guard twice.
    for (Stmt *at = call; at; at = at->parent->parent_stmt()) {
      if (at->is<RangeForStmt>() || at->is<WhileStmt>()) {
        site.loops.push_back(site.suffix.size());
        site.suffix.push_back(at);
        if (at->is<RangeForStmt>() && used.insert(at).second)
          site.live.push_back(at);
      } else {
        TI_ERROR_IF(at != call && !at->is<IfStmt>(),
                    "Vulkan recursive real_func cannot suspend this scope");
      }
      bool past = false;
      for (auto &stmt : at->parent->statements) {
        if (stmt.get() == at)
          past = true;
        else if (past)
          site.suffix.push_back(stmt.get());
        else
          available.insert(stmt.get());
      }
    }
    auto record_argument = [&](Stmt *stmt) {
      if (auto *arg = stmt->cast<ArgLoadStmt>())
        site.arguments.insert(arg->arg_id.front());
    };
    auto keep = [&](Stmt *input) {
      if (available.count(input) && used.insert(input).second) {
        record_argument(input);
        site.live.push_back(input);
      }
    };
    size_t next_loop = 0;
    for (size_t index = 0; index < site.suffix.size(); ++index) {
      auto *stmt = site.suffix[index];
      // The next iteration defines its own locals, even when a statement
      // with the same IR identity executed before this call.
      if (next_loop < site.loops.size() && index == site.loops[next_loop]) {
        ++next_loop;
        walk_scope(stmt, [&](Stmt *s) { available.erase(s); });
      }
      // Fast lowering may keep temporaries for the callee result or the
      // return value. If the first use is an unconditional whole-slot
      // store, recreate the slot without spilling its dead contents.
      // A store inside a conditional or a loop cannot prove this.
      if (auto *store = stmt->cast<LocalStoreStmt>()) {
        auto *slot = store->dest->cast<AllocaStmt>();
        if (slot && !slot->is_shared && !used.count(slot) &&
            slot->ret_type.ptr_removed()->is<PrimitiveType>() &&
            slot->ret_type.ptr_removed() == store->val->ret_type &&
            available.erase(slot)) {
          site.fresh.push_back(slot);
        }
      }
      walk_scope(stmt, [&](Stmt *user) {
        record_argument(user);
        for (auto *input : user->get_operands()) {
          if (!available.count(input))
            continue;
          // Rebuild a local element address from the saved array and
          // index. A pointer into the child's storage must never escape.
          if (auto *ptr = input->cast<MatrixPtrStmt>();
              ptr && ptr->origin->is<AllocaStmt>()) {
            keep(ptr->origin);
            keep(ptr->offset);
          }
          keep(input);
        }
      });
      // A return in a branch also ends its enclosing block on this path.
      // Inside loops keep the bounds and state used to reconstruct the loop.
      if (next_loop == site.loops.size() && stmt->is<ReturnStmt>())
        break;
    }
    return site;
  }

  FrameColumn frame_column(SType type, int capacity) {
    TI_ASSERT(capacity > 0);
    return {type, ir_->alloca_variable(ir_->get_array_type(type, capacity))};
  }

  Value frame_address(const FrameColumn &column, Value index) {
    auto ptr = ir_->get_pointer_type(column.type, spv::StorageClassFunction);
    return ir_->make_value(spv::OpAccessChain, ptr, column.storage, index);
  }

  static bool rematerialize(Stmt *s) {
    if (auto *ptr = s->cast<MatrixPtrStmt>())
      return ptr->origin->is<AllocaStmt>();
    return s->is<ConstStmt>() || s->is<ArgLoadStmt>() || s->is<GetRootStmt>();
  }

  // Private return values use the callable's logical shape, without the
  // padding of the host argument buffer. Round narrow scalars up to a word.
  static size_t frame_value_bytes(DataType type) {
    if (auto *structure = type->cast<lang::StructType>()) {
      size_t total = 0;
      for (const auto &member : structure->elements())
        total += frame_value_bytes(member.type);
      return total;
    }
    if (auto *tensor = type->cast<TensorType>())
      return size_t(tensor->get_num_elements()) *
             frame_value_bytes(tensor->get_element_type());
    TI_ERROR_IF(!type->is<PrimitiveType>() || data_type_size(type) <= 0,
                "Cannot size Vulkan real_func frame value of type {}",
                type->to_string());
    return std::max(4, data_type_size(type));
  }

  // Estimate the private columns before declaring any OpTypeArray. A
  // single continuation has an implicit return address. Scalar columns
  // are shared by type across sites. Charge aggregates separately since
  // even matching array shapes can have distinct SPIR-V type IDs.
  int frame_capacity(const CallStack &stack, size_t first) const {
    constexpr size_t target_bytes = 4096;
    constexpr size_t min_depth = 64;
    size_t bytes = stack.sites.size() > 1 ? 4 : 0;
    std::map<const Type *, size_t> peak;
    for (const auto &site : stack.sites) {
      std::map<const Type *, size_t> used;
      auto account = [&](DataType dt) {
        if (dt->is<PrimitiveType>() && data_type_size(dt) > 0) {
          if (++used[dt] <= peak[dt])
            return;
          peak[dt] = used[dt];
        } else if (!vulkan_stack_limit_ && !dt->is<TensorType>()) {
          // Preserve the conservative default for compound returns.
          bytes = target_bytes;
          return;
        }
        bytes += frame_value_bytes(dt);
      };
      const auto &[fn, bindings] = pending_functions_[first + site.owner]->first;
      for (int arg : site.arguments)
        if (!bindings.count(arg))
          account(fn->args_type->elements()[arg].type);
      for (auto *s : site.live) {
        if (rematerialize(s))
          continue;
        if (s->is<RangeForStmt>())
          account(PrimitiveType::i32);
        else
          account(s->ret_type.ptr_removed());
      }
    }
    if (!bytes)
      return 0;
    if (!vulkan_stack_limit_)
      return int(std::max(min_depth, target_bytes / bytes));
    TI_ERROR_IF(bytes > vulkan_stack_limit_,
                "vulkan_stack_limit={} bytes cannot hold one real_func "
                "frame ({} bytes required)", vulkan_stack_limit_, bytes);
    return int(vulkan_stack_limit_ / bytes);
  }

  void check_frame_capacity(const CallStack &stack, Value depth) {
    auto type = ir_->i32_type();
    auto full = ir_->new_label(), push = ir_->new_label();
    auto limit = ir_->int_immediate_number(type, stack.capacity);
    auto room = ir_->lt(depth, limit);
    ir_->make_inst(spv::OpSelectionMerge, push, spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, room, push, full);
    ir_->start_label(full);
    record_capacity_overflow(0, nullptr, SparseOverflowKind::CallStack,
                             stack.capacity);
    if (stack.cycle && stack.cycle->empty_result.id) {
      ir_->make_inst(spv::OpReturnValue, stack.cycle->empty_result);
    } else if (current_function_->rets.empty()) {
      ir_->make_inst(spv::OpReturn);
    } else {
      std::vector<SType> types;
      flatten_function_types(current_function_->ret_type, types);
      std::vector<Value> zeros;
      for (auto t : types)
        zeros.push_back(ir_->get_zero(t));
      size_t index = 0;
      ir_->make_inst(spv::OpReturnValue,
                     compose_function_value(current_function_->ret_type, zeros, index));
    }
    ir_->start_label(push);
  }

  void suspend_call(FuncCallStmt *call) {
    auto &loop = *tail_loop_;
    auto &stack = *loop.stack;
    auto site = std::find_if(stack.sites.begin(), stack.sites.end(),
                             [&](const auto &s) {
                               return s.owner == stack.owner && s.call == call;
                             });
    TI_ASSERT(site != stack.sites.end());
    site->emitted = true;
    auto depth = ir_->load_variable(stack.depth, ir_->i32_type());
    if (stack.capacity)
      check_frame_capacity(stack, depth);
    if (stack.sites.size() > 1) {
      const auto pc = stack.entries + (site - stack.sites.begin());
      ir_->store_variable(frame_address(stack.return_pc, depth),
                          ir_->int_immediate_number(ir_->i32_type(), int(pc)));
    }
    // Each depth has exactly one continuation. Sites reuse columns of
    // identical SPIR-V type, even when their live values are unrelated.
    std::map<uint32_t, size_t> used;
    site->saved.clear();
    auto save = [&](Value value) {
      auto &columns = stack.columns[value.stype.id];
      auto index = used[value.stype.id]++;
      if (index == columns.size())
        columns.push_back(frame_column(value.stype, stack.capacity));
      site->saved.push_back(columns[index]);
      ir_->store_variable(frame_address(columns[index], depth), value);
    };
    for (int arg : site->arguments)
      if (!function_descriptors_.count(arg))
        save(function_arguments_.at(arg));
    for (auto *s : site->live) {
      if (rematerialize(s))
        continue;
      Value value;
      if (auto *slot = s->cast<AllocaStmt>()) {
        auto dt = slot->ret_type.ptr_removed();
        TI_ERROR_IF(slot->is_shared ||
                        !(dt->is<PrimitiveType>() || dt->is<TensorType>()),
                    "Vulkan recursive real_func requires private local storage across a call");
        if (auto it = local_values_.find(slot); it != local_values_.end()) {
          value = it->second;
        } else {
          auto type = dt->is<TensorType>() ? stack.array_types.at(slot)
                                          : ir_->get_primitive_type(dt);
          value = ir_->load_variable(ir_->query_value(slot->raw_name()), type);
        }
      } else {
        value = ir_->query_value(s->raw_name());
        TI_ERROR_IF(value.stype.flag == TypeKind::kPtr,
                    "Vulkan recursive real_func cannot suspend a pointer");
      }
      save(value);
    }
    ir_->store_variable(stack.depth, ir_->add(depth, ir_->const_i32_one_));
  }

  void return_to_caller(Value value) {
    auto &loop = *tail_loop_;
    auto &stack = *loop.stack;
    auto depth = ir_->load_variable(stack.depth, ir_->i32_type());
    if (stack.cycle && stack.cycle->empty_result.id) {
      auto empty = stack.cycle->empty_result;
      value = value.id ? ir_->make_value(spv::OpCompositeInsert, empty.stype, value,
                                         empty, stack.cycle->results.at(value.stype.id))
                       : empty;
    }
    auto done = ir_->new_label(), pop = ir_->new_label();
    auto empty = ir_->eq(depth, ir_->const_i32_zero_);
    ir_->make_inst(spv::OpSelectionMerge, pop, spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, empty, done, pop);
    ir_->start_label(done);
    if (value.id)
      ir_->make_inst(spv::OpReturnValue, value);
    else
      ir_->make_inst(spv::OpReturn);
    ir_->start_label(pop);
    if (value.id)
      ir_->store_variable(stack.result, value);
    auto index = ir_->sub(depth, ir_->const_i32_one_);
    ir_->store_variable(stack.depth, index);
    auto pc = stack.sites.size() > 1
                  ? ir_->load_variable(frame_address(stack.return_pc, index),
                                       stack.return_pc.type)
                  : ir_->int_immediate_number(ir_->i32_type(), int(stack.entries));
    ir_->store_variable(loop.slots.back(), pc);
    transfer_frame();
  }

  void resume_call(const Continuation &site) {
    auto &stack = *tail_loop_->stack;
    auto depth = ir_->load_variable(stack.depth, ir_->i32_type());
    size_t next = 0;
    auto restore = [&] {
      const auto &column = site.saved.at(next++);
      return ir_->load_variable(frame_address(column, depth), column.type);
    };
    for (int arg : site.arguments)
      if (!function_descriptors_.count(arg))
        function_arguments_.at(arg) = restore();
    for (auto *slot : site.fresh)
      slot->accept(this);
    for (auto *s : site.live) {
      if (rematerialize(s)) {
        s->accept(this);
        continue;
      }
      auto value = restore();
      if (s->is<AllocaStmt>()) {
        if (auto it = local_values_.find(s); it != local_values_.end()) {
          it->second = value;
        } else {
          auto ptr = ir_->alloca_variable(value.stype);
          ir_->register_value(s->raw_name(), ptr);
          ir_->store_variable(ptr, value);
        }
      } else {
        ir_->register_value(s->raw_name(), value);
      }
    }
    auto *callee = site.call->func;
    if (!callee->rets.empty()) {
      auto type = stack.cycle && stack.cycle->empty_result.id
                      ? stack.cycle->empty_result.stype
                      : function_result_type(callee);
      auto result = ir_->load_variable(stack.result, type);
      ir_->register_value(site.call->raw_name(), unpack_result(stack.cycle, callee, result));
    }
    resume_suffix(site, site.loops.size());
  }

  void resume_suffix(const Continuation &site, size_t level) {
    size_t begin = 0;
    if (level) {
      auto index = site.loops.at(level - 1);
      auto *loop = site.suffix.at(index);
      auto resume = [&] { resume_suffix(site, level - 1); };
      if (auto *range = loop->cast<RangeForStmt>())
        emit_range_loop(range, resume);
      else
        emit_while_loop(loop->as<WhileStmt>(), resume);
      begin = index + 1;
    }
    auto end = level < site.loops.size() ? site.loops[level] : site.suffix.size();
    for (size_t i = begin; i < end && !gen_label_; ++i)
      site.suffix[i]->accept(this);
  }

  struct TailLoop {
    std::unique_ptr<CallStack> stack;
    uint32_t symbol_id{0};
    spirv::Label head, again, merge;
    std::vector<Value> slots;
    ReturnFold fold;
    Value accumulator;
  };

  void begin_tail_loop(std::vector<Value> &arguments,
                       ReturnFold fold,
                       std::unique_ptr<CallStack> stack,
                       Function *function) {
    auto &loop = tail_loop_.emplace();
    if (stack) {
      stack->depth = ir_->alloca_variable(ir_->i32_type());
      ir_->store_variable(stack->depth, ir_->const_i32_zero_);
      if (stack->cycle && stack->cycle->empty_result.id)
        stack->result = ir_->alloca_variable(stack->cycle->empty_result.stype);
      else if (!function->rets.empty())
        stack->result = ir_->alloca_variable(function_result_type(function));
      if (stack->sites.size() > 1)
        stack->return_pc = frame_column(ir_->i32_type(), stack->capacity);
      loop.stack = std::move(stack);
    }
    loop.fold = std::move(fold);
    if (auto *plan = loop.fold.replay.get()) {
      plan->depth = ir_->alloca_variable(ir_->i32_type());
      ir_->store_variable(plan->depth, ir_->const_i32_zero_);
      if (!plan->call->func->rets.empty())
        plan->result = ir_->alloca_variable(function_result_type(plan->call->func));
    }
    if (loop.fold.op != spv::OpNop) {
      auto type = ir_->i32_type();
      loop.accumulator = ir_->alloca_variable(type);
      ir_->store_variable(loop.accumulator, ir_->int_immediate_number(
                                                type, loop.fold.op == spv::OpIMul ? 1 : 0));
    }
    loop.head = ir_->new_label();
    loop.again = ir_->new_label();
    loop.merge = ir_->new_label();
    for (auto argument : arguments) {
      auto slot = ir_->alloca_variable(argument.stype);
      ir_->store_variable(slot, argument);
      loop.slots.push_back(slot);
    }
    auto body = ir_->new_label();
    ir_->make_inst(spv::OpBranch, loop.head);
    ir_->start_label(loop.head);
    ir_->make_inst(spv::OpLoopMerge, loop.merge, loop.again,
                   spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranch, body);
    ir_->start_label(body);
    for (size_t i = 0; i < arguments.size(); ++i)
      arguments[i] = ir_->load_variable(loop.slots[i], arguments[i].stype);
  }

  static bool image_resource(ParameterType type) {
    return type == ParameterType::kTexture || type == ParameterType::kRWTexture ||
           type == ParameterType::kAccelerationStructure;
  }

  // Field paths use this task's root bindings. Pointer recycling is inline
  // on Vulkan. List generation and traversal still belong to the kernel.
  // A forwarded ndarray must still originate in an explicit parameter.
  static bool unsupported_function_op(Stmt *s, const Function &function) {
    auto array = [&](const std::vector<int> &path) {
      return path.size() == 1 && path[0] >= 0 &&
             size_t(path[0]) < function.parameter_list.size() &&
             function.parameter_list[path[0]].ptype == ParameterType::kNdarray;
    };
    auto field_node = [](const SNode *node) {
      return node && (node->type == SNodeType::root ||
                      node->type == SNodeType::dense ||
                      node->type == SNodeType::pointer ||
                      node->type == SNodeType::bitmasked ||
                      node->type == SNodeType::hash ||
#if defined(TI_VULKAN_DYNAMIC)
                      node->type == SNodeType::dynamic ||
#endif
                      node->type == SNodeType::place);
    };
    auto addressable = [&](Stmt *ptr) {
      if (ptr->is<DynamicSharedPtrStmt>())
        return true;
      while (auto *component = ptr->cast<MatrixPtrStmt>())
        ptr = component->origin;
      if (auto *field = ptr->cast<GetChStmt>())
        return field_node(field->output_snode);
      if (auto *slot = ptr->cast<AllocaStmt>())
        return slot->is_shared;
      if (auto *address = ptr->cast<ExternalPtrStmt>()) {
        auto *base = address->base_ptr->cast<ArgLoadStmt>();
        return base && array(base->arg_id);
      }
      return false;
    };
    auto resource = [&](const std::vector<int> &path) {
      return array(path) ||
             (path.size() == 1 && path[0] >= 0 &&
              size_t(path[0]) < function.parameter_list.size() &&
              image_resource(function.parameter_list[path[0]].ptype));
    };
    if (auto *arg = s->cast<ArgLoadStmt>())
      return arg->is_ptr && !resource(arg->arg_id);
    if (s->is<TexturePtrStmt>() || s->is<TextureOpStmt>() ||
        s->is<AccelerationStructurePtrStmt>())
      return false;
    // A helper can walk its own serial range. It cannot refer to a
    // caller's offloaded loop index or introduce another parallel task.
    if (auto *index = s->cast<LoopIndexStmt>())
      return !index->loop->is<RangeForStmt>();
    if (auto *next = s->cast<ContinueStmt>())
      return !next->scope || !(next->scope->is<RangeForStmt>() ||
                               next->scope->is<WhileStmt>());
    if (auto *root = s->cast<GetRootStmt>())
      return !field_node(root->root());
    if (auto *lookup = s->cast<SNodeLookupStmt>())
      return !field_node(lookup->snode);
    if (auto *child = s->cast<GetChStmt>())
      return !field_node(child->input_snode) || !field_node(child->output_snode);
    if (auto *op = s->cast<SNodeOpStmt>()) {
      if (op->op_type == SNodeOpType::length && op->snode->vulkan_runtime_axes)
        return false;
#if defined(TI_VULKAN_DYNAMIC)
      if (op->snode->type == SNodeType::dynamic) {
        return op->op_type != SNodeOpType::allocate &&
               op->op_type != SNodeOpType::length &&
               op->op_type != SNodeOpType::activate &&
               op->op_type != SNodeOpType::deactivate &&
               op->op_type != SNodeOpType::is_active;
      }
#endif
      return (op->snode->type != SNodeType::pointer &&
              op->snode->type != SNodeType::hash &&
              op->snode->type != SNodeType::bitmasked) ||
             (op->op_type != SNodeOpType::activate &&
              op->op_type != SNodeOpType::deactivate &&
              op->op_type != SNodeOpType::is_active);
    }
    if (auto *op = s->cast<InternalFuncStmt>()) {
      const auto &name = op->func_name;
      return op->with_runtime_context ||
             !(name == "workgroupBarrier" || name == "workgroupMemoryBarrier" ||
               name == "localInvocationId" || name == "vkGlobalThreadIdx" ||
               name.rfind("composite_extract_", 0) == 0 ||
               name.rfind("vulkan_ray_query_", 0) == 0 ||
               name.rfind("subgroup", 0) == 0);
    }
    if (auto *shape = s->cast<ExternalTensorShapeAlongAxisStmt>())
      return !resource(shape->arg_id);
    if (s->is<ExternalPtrStmt>() || s->is<DynamicSharedPtrStmt>())
      return !addressable(s);
    if (auto *load = s->cast<GlobalLoadStmt>())
      return !addressable(load->src);
    if (auto *store = s->cast<GlobalStoreStmt>())
      return !addressable(store->dest);
    if (auto *atomic = s->cast<AtomicOpStmt>())
      return !addressable(atomic->dest);
    return !(s->is<RangeForStmt>() || s->is<WhileStmt>() ||
             s->is<WhileControlStmt>() || s->is<LinearizeStmt>() ||
             s->is<AllocaStmt>() || s->is<ConstStmt>() || s->is<UnaryOpStmt>() ||
             s->is<BinaryOpStmt>() || s->is<TernaryOpStmt>() ||
             s->is<LocalLoadStmt>() || s->is<LocalStoreStmt>() ||
             s->is<MatrixInitStmt>() || s->is<MatrixPtrStmt>() ||
             s->is<GetElementStmt>() || s->is<FuncCallStmt>() ||
             s->is<IfStmt>() || s->is<ReturnStmt>());
  }

  FunctionLayout &function_layout(Function *function) {
    auto [iter, inserted] = function_layouts_.try_emplace(function);
    auto &layout = iter->second;
    if (inserted) {
      if (!function->backend_inline()) {
        for (const auto &parameter : function->parameter_list) {
          TI_ERROR_IF(parameter.ptype != ParameterType::kScalar &&
                          parameter.ptype != ParameterType::kNdarray &&
                          !image_resource(parameter.ptype),
                      "SPIR-V real_func requires values or whole resources. "
                      "Use ti.func for other resources.");
        }
        const auto unsupported = irpass::analysis::gather_statements(
            function->ir.get(), [&](Stmt *stmt) {
              return unsupported_function_op(stmt, *function);
            });
        TI_ERROR_IF(!unsupported.empty(),
                    "SPIR-V real_func does not support {}. Use ti.func for "
                    "other control flow or resource operations.",
                    unsupported.front()->type());
      }
      // Decide the physical type before emitting any workgroup load/store.
      // Every descriptor specialization of this body uses the same decision.
      layout.texture_uses = collect_resource_usage(function->ir.get());
      for (size_t i = 0; i < function->parameter_list.size(); ++i) {
        auto type = function->parameter_list[i].ptype;
        if (type == ParameterType::kNdarray || image_resource(type)) {
          auto operand =
              layout.value_types.size() + layout.descriptor_operands.size();
          layout.descriptor_operands.emplace(operand, static_cast<int>(i));
        } else {
          flatten_function_types(function->args_type->elements()[i].type,
                                 layout.value_types);
        }
      }
    }
    return layout;
  }

  size_t emit_function_unit(FuncCallStmt *invocation, PendingFunction *caller) {
    auto *function = invocation->func;
    auto &layout = function_layout(function);
    const DescriptorPaths empty;
    const auto &parent = caller ? caller->first.second : empty;
    auto bindings = call_descriptors(invocation, layout, parent);
    auto [it, fresh] =
        function_units_.try_emplace(std::make_pair(function, std::move(bindings)));
    auto &unit = it->second;
    if (!fresh)
      return unit.symbol.id ? kFinished : unit.position;

    // The (function, descriptor paths) key closes both cycles and converging
    // paths such as f(a,b) -> f(b,b). Charge only newly discovered states
    // while this function is active. Multiple recursive call sites can
    // otherwise generate factorially many permutations in one shader.
    if (!layout.open_variants)
      layout.discovered_variants = 0;
    const size_t arity = layout.descriptor_operands.size();
    ++layout.discovered_variants;
    TI_ERROR_IF(layout.discovered_variants > 1 + arity * arity,
                "Vulkan recursive real_func descriptor bindings exceed "
                "the per-function state budget of {}", 1 + arity * arity);
    ++layout.open_variants;
    unit.position = pending_functions_.size();
    pending_functions_.push_back(&*it);
    const auto low = emit_function_units(function->ir.get(), &*it);
    if (low < unit.position)
      return low;
    emit_function_component(unit.position);
    pending_functions_.resize(unit.position);
    return kFinished;
  }

  void emit_function_component(size_t first) {
    TI_COMPILE_PROFILER("cpp.compile.spirv.function_body_emit");
    auto *function = pending_functions_[first]->first.first;
    const auto &parameters = function_layouts_.at(function).value_types;
    const size_t count = pending_functions_.size() - first;
    auto cycle = count > 1 ? cycle_layout(first) : nullptr;
    const bool mixed_result = cycle && cycle->empty_result.id;
    const auto result = mixed_result ? cycle->empty_result.stype
                                     : function_result_type(function);
    const bool recursive = !pending_functions_[first]->second.recursive_edges.empty();
    ReturnFold fold;
    bool suspend = mixed_result;
    for (size_t i = first; i < pending_functions_.size(); ++i) {
      auto &member = *pending_functions_[i];
      auto *callee = member.first.first;
      auto &layout = function_layouts_.at(callee);
      --layout.open_variants;
      member.second.cycle = cycle;
      for (auto *call : member.second.recursive_edges) {
        // An unconditional self-call needs an earlier exit, even in a void
        // function where falling through the end normally implies a return.
        auto *block = call->parent;
        if (!block->parent_stmt() && call->func == callee) {
          bool exit = false;
          for (const auto &stmt : block->statements) {
            if (stmt.get() == call)
              break;
            if (irpass::analysis::any_statement(
                    stmt.get(), [](Stmt *s) { return s->is<ReturnStmt>(); })) {
              exit = true;
              break;
            }
          }
          TI_ERROR_IF(!exit, "Vulkan recursive real_func has no exit before "
                             "its unconditional self-call");
        }
        // Descriptor variants share one immutable body and return proof.
        if (suspend || fold.operands.count(call) || returns_call_result(call, fold))
          continue;
        fold = {};
        fold.replay = std::make_unique<ReturnReplay>();
        suspend = count != 1 || member.second.recursive_edges.size() != 1 ||
                  !plan_return_replay(call, layout, *fold.replay);
      }
    }

    // A single body keeps its original ABI. A cycle adds one private selector
    // and shares one set of parallel-assignment slots across all its entries.
    std::vector<SType> dispatch;
    if (count > 1) {
      dispatch = cycle ? cycle->types : parameters;
      dispatch.push_back(ir_->i32_type());
    }
    const auto &types = count > 1 ? dispatch : parameters;
    auto symbol = ir_->new_function(result, types);
    if (compact_aot_ && !recursive && !function->backend_inline() &&
        function->func_key.func_name.rfind("$ti.value.", 0) == 0)
      ir_->debug_name(spv::OpName, symbol, function->func_key.func_name);
    auto arguments = ir_->start_function(symbol, result, types,
                                         function->backend_inline());
    if (recursive) {
      std::unique_ptr<CallStack> stack;
      if (suspend) {
        fold = {};
        stack = std::make_unique<CallStack>();
        stack->entries = count;
        stack->cycle = cycle.get();
        for (size_t i = 0; i < count; ++i) {
          auto &member = *pending_functions_[first + i];
          auto caller_type = function_result_type(member.first.first);
          for (auto *call : member.second.recursive_edges) {
            // A sibling may need a frame, but forwarding the same result
            // directly can reuse the current caller's continuation. A fold
            // still has arithmetic to do and must resume in this mode.
            ReturnFold proof;
            if (function_result_type(call->func).id == caller_type.id &&
                returns_call_result(call, proof) && proof.operands.empty()) {
              stack->tail_calls.insert(call);
            } else {
              stack->sites.push_back(plan_continuation(i, call));
            }
          }
        }
        stack->capacity = frame_capacity(*stack, first);
        if (count == 1)
          arguments.push_back(ir_->const_i32_zero_);
      }
      begin_tail_loop(arguments, std::move(fold), std::move(stack), function);
      tail_loop_->symbol_id = symbol.id;
    }
    std::vector<spirv::Label> cases;
    spirv::Label merge;
    for (size_t i = 0; i < count; ++i) {
      auto &unit = pending_functions_[first + i]->second;
      unit.symbol = symbol;
      if (count > 1)
        unit.entry = static_cast<int>(i);
    }
    auto *stack = suspend ? tail_loop_->stack.get() : nullptr;
    if (stack)
      stack->entry_depth = ir_->load_variable(stack->depth, ir_->i32_type());
    const size_t states = count + (stack ? stack->sites.size() : 0);
    if (states > 1) {
      for (size_t i = 0; i < states; ++i)
        cases.push_back(ir_->new_label());
      merge = ir_->new_label();
      std::vector<uint32_t> targets;
      for (uint32_t i = 0; i < cases.size(); ++i) {
        targets.push_back(i);
        targets.push_back(cases[i].id);
      }
      ir_->make_inst(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpSwitch, arguments.back(), merge, targets);
      arguments.pop_back();
    }
    for (size_t i = 0; i < states; ++i) {
      if (states > 1) {
        ir_->start_label(cases[i]);
        ir_->clear_statement_values();
      }
      const auto *site = i < count ? nullptr : &stack->sites[i - count];
      // Fast compilation can retain dead statements after a return.
      if (site && !site->emitted) {
        ir_->make_inst(spv::OpUnreachable);
        continue;
      }
      const size_t owner = site ? site->owner : i;
      if (stack)
        stack->owner = owner;
      const auto &[callee, paths] = pending_functions_[first + owner]->first;
      if (cycle) {
        std::vector<Value> inputs;
        for (auto index : cycle->lanes.at(callee))
          inputs.push_back(arguments[index]);
        begin_function_body(callee, paths, inputs);
      } else {
        begin_function_body(callee, paths, arguments);
      }
      if (site)
        resume_call(*site);
      else
        callee->ir->accept(this);
      end_function_body(callee);
    }
    if (states > 1) {
      ir_->start_label(merge);
      ir_->make_inst(spv::OpUnreachable);
    }
    if (recursive) {
      ir_->start_label(tail_loop_->again);
      ir_->make_inst(spv::OpBranch, tail_loop_->head);
      ir_->start_label(tail_loop_->merge);
      if (tail_loop_->fold.replay)
        emit_return_replay(function, pending_functions_[first]->first.second, arguments);
      else
        ir_->make_inst(spv::OpUnreachable);
      tail_loop_.reset();
    }
    ir_->make_inst(spv::OpFunctionEnd);
  }

  // The descent exits with the terminating frame's arguments and value.
  // Restore one caller at a time. The suffix consumes the previous result
  // just as it would after an ordinary function call.
  void emit_return_replay(Function *function, const DescriptorPaths &bindings,
                          const std::vector<Value> &arguments) {
    auto &loop = *tail_loop_;
    auto &plan = *loop.fold.replay;
    const auto head = ir_->new_label();
    const auto body = ir_->new_label();
    const auto done = ir_->new_label();
    loop.merge = ir_->new_label();
    ir_->make_inst(spv::OpBranch, head);
    ir_->start_label(head);
    auto type = ir_->i32_type();
    auto depth = ir_->load_variable(plan.depth, type);
    auto more = ir_->ne(depth, ir_->const_i32_zero_);
    ir_->make_inst(spv::OpLoopMerge, done, loop.merge, spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, more, body, done);
    ir_->start_label(body);
    ir_->store_variable(plan.depth, ir_->sub(depth, ir_->const_i32_one_));
    for (const auto &step : plan.steps) {
      auto slot = loop.slots[step.slot];
      auto current = ir_->load_variable(slot, type);
      auto amount = ir_->int_immediate_number(type, step.amount);
      ir_->store_variable(slot, ir_->make_value(step.inverse, type, current, amount));
    }
    std::vector<Value> frame;
    for (size_t i = 0; i < arguments.size(); ++i)
      frame.push_back(ir_->load_variable(loop.slots[i], arguments[i].stype));

    ir_->clear_statement_values();
    begin_function_body(function, bindings, frame);
    const auto result = function_result_type(function);
    if (!function->rets.empty())
      ir_->register_value(plan.call->raw_name(),
                          ir_->load_variable(plan.result, result));
    for (auto *stmt : plan.suffix)
      stmt->accept(this);
    end_function_body(function);
    ir_->start_label(loop.merge);
    ir_->make_inst(spv::OpBranch, head);
    ir_->start_label(done);
    if (function->rets.empty())
      ir_->make_inst(spv::OpReturn);
    else
      ir_->make_inst(spv::OpReturnValue, ir_->load_variable(plan.result, result));
  }

  void begin_function_body(Function *function,
                           const DescriptorPaths &bindings,
                           const std::vector<Value> &arguments) {
    current_function_ = function;
    function_descriptors_ = bindings;
    size_t index = 0;
    function_arguments_.resize(function->parameter_list.size());
    for (size_t i = 0; i < function_arguments_.size(); ++i) {
      if (!function_descriptors_.count(i))
        function_arguments_[i] = compose_function_value(
            function->args_type->elements()[i].type, arguments, index);
    }
    TI_ASSERT(index == arguments.size());
  }

  void finish_void_function() {
    if (tail_loop_ && tail_loop_->stack)
      return_to_caller({});
    else if (tail_loop_ && tail_loop_->fold.replay)
      ir_->make_inst(spv::OpBranch, tail_loop_->merge);
    else
      ir_->make_inst(spv::OpReturn);
    gen_label_ = true;
  }

  void end_function_body(Function *function) {
    if (!gen_label_ && function->rets.empty())
      finish_void_function();
    TI_ASSERT_INFO(gen_label_, "SPIR-V value helper must end with a return");
    TI_ERROR_IF(tail_loop_ && !function_layouts_.at(function).shared_arrays.empty(),
                "Recursive real_func cannot rebind model-sized SharedArray");
    current_function_ = nullptr;
    function_descriptors_.clear();
    function_arguments_.clear();
    gen_label_ = false;
    root_stmts_.clear();
    ptr_to_buffers_.clear();
    ptr_to_chunk_idx_.clear();
    bit_ptr_bit_offsets_.clear();
  }
  void finish_block(spirv::Label target) {
    // A continue may terminate an if arm or an entire loop body. Emit the
    // fallthrough edge only when the body did not already emit its own edge.
    if (!gen_label_) {
      ir_->make_inst(spv::OpBranch, target);
    }
    gen_label_ = false;
  }

  // Consult the final effects of each place across *all* aliases. For
  // example an f32 atomic and a u32 load can address the very same place.
  bool root_binding_needs_coherence(const BufferInfo &buffer,
                                    uint32_t id) const {
    if (!coherent_roots_.count(buffer))
      return false;
    const auto uses = dense_uses_.find(id);
    if (uses == dense_uses_.end() || unknown_access_roots_.count(buffer))
      return true;
    for (const auto &use : uses->second) {
      if (needs_coherence(dense_place_access_.at(use.place->id)))
        return true;
    }
    return false;
  }

  // Keep all stores and possibly dependent reads on the original coherent
  // variable. Redirect only loads of proven read-only places, after seeing
  // every write, including writes in other branches. Use buffer_argument to
  // give the new binding its own block type: reusing the coherent block type
  // lost the benefit on NVIDIA even with distinct descriptor numbers.
  void separate_dense_reads(const BufferInfo &buffer,
                            const spirv::Value &original,
                            std::vector<spirv::Value> &views) {
    // Each storage width has its own typed pointer and array stride.
    auto uses = dense_uses_.find(original.id);
    if (uses == dense_uses_.end() || unknown_access_roots_.count(buffer))
      return;
    // Remain within the Vulkan core minimum, including for offline AOT.
    // Count even uniform and access-only binds against this budget. Skip
    // arrays and other resource classes with separate descriptor limits.
    constexpr size_t kPortableStorageBindings = 4;
    if (task_attribs_.buffer_binds.size() >= kPortableStorageBindings ||
        !texture_binds_.empty() || !acceleration_structure_binds_.empty() ||
        std::any_of(task_attribs_.buffer_binds.begin(),
                    task_attribs_.buffer_binds.end(),
                    [](const auto &bind) { return bind.chunk_count != 0; }))
      return;
    spirv::Value view;
    for (auto &read : uses->second) {
      if (!read.chain.word_count() ||
          dense_place_access_.at(read.place->id) != BufferBind::kAccessRead)
        continue;
      if (!view.id) {
        const int binding = binding_head_++;
        auto storage = ir_->get_taichi_uint_type(read.place->dt);
        view = ir_->buffer_argument(ir_->get_primitive_type(storage), 0, binding,
                                    buffer_instance_name(buffer) + "_readonly");
        ir_->decorate(spv::OpDecorate, view, spv::DecorationNonWritable);
        // Both descriptors point at the same allocation. Preserve its full
        // effects for runtime barrier planning, like existing typed aliases.
        task_attribs_.buffer_binds.push_back(
            BufferBind{buffer, binding, 0, BufferBind::kAccessReadWrite});
        views.push_back(view);
      }
      // OpAccessChain <result type> <result> <base> <member> <index>
      TI_ASSERT(read.chain[3] == original.id);
      read.chain[3] = view.id;
    }
  }

  void emit_headers() {
    // A store followed by a load in the same invocation can otherwise
    // observe the previous dispatch's value on Vulkan. Keep all original
    // typed aliases coherent whenever reads and writes may overlap.
    std::vector<spirv::Value> read_views;
    for (const auto &[key, value] : buffer_value_map_) {
      const auto &buffer = key.first;
      if (buffer.type == BufferType::Root &&
          !root_binding_needs_coherence(buffer, value.id))
        continue;
      const auto access = buffer_access_map_.find(buffer);
      if (buffer.type != BufferType::Args && buffer.type != BufferType::ArgPack &&
          buffer.type != BufferType::Rets && access != buffer_access_map_.end() &&
          access->second == BufferBind::kAccessReadWrite) {
        ir_->decorate(spv::OpDecorate, value, spv::DecorationCoherent);
        if (buffer.type == BufferType::Root && !dense_uses_.empty()) {
          separate_dense_reads(buffer, value, read_views);
        }
      }
    }
    std::array<int, 3> group_size = {
        task_attribs_.advisory_num_threads_per_group, 1, 1};
    ir_->set_work_group_size(group_size, model_block_x_);
    std::sort(task_attribs_.model_shared_arrays.begin(),
              task_attribs_.model_shared_arrays.end(),
              [](const auto &a, const auto &b) {
                return a.allocation_id < b.allocation_id;
              });
    if (task_attribs_.has_model_workgroup())
      task_attribs_.device_range_dispatch_version = 0;
    std::vector<spirv::Value> buffers;
    if (caps_->get(DeviceCapability::spirv_version) > 0x10300) {
      buffers = shared_array_binds_;
      buffers.insert(buffers.end(), read_views.begin(), read_views.end());
      // One buffer can be bound to different bind points but has to be unique
      // in OpEntryPoint interface declarations.
      // From Spec: before SPIR-V version 1.4, duplication of these interface id
      // is tolerated. Starting with version 1.4, an interface id must not
      // appear more than once.
      std::unordered_set<spirv::Value, spirv::ValueHasher> entry_point_values;
      for (const auto &bb : task_attribs_.buffer_binds) {
        for (auto &it : buffer_value_map_) {
          if (it.first.first == bb.buffer) {
            entry_point_values.insert(it.second);
          }
        }
      }
      buffers.insert(buffers.end(), entry_point_values.begin(),
                     entry_point_values.end());
    }
    ir_->commit_kernel_function(kernel_function_, "main", buffers,
                                group_size);  // kernel entry
  }

  void generate_gc_noop_kernel(OffloadedStmt *stmt) {
    // G1.b: emit a serial-shaped kernel whose body is empty. The pool
    // freelist is maintained inline by pointer_deactivate, so no GC work
    // is required at this scheduling point.
    task_attribs_.name = task_name_;
    task_attribs_.task_type = OffloadedTaskType::serial;
    task_attribs_.advisory_total_num_threads = 1;
    task_attribs_.advisory_num_threads_per_group = 1;
    ir_->start_function(kernel_function_);
    ir_->make_inst(spv::OpReturn);
    ir_->make_inst(spv::OpFunctionEnd);
    task_attribs_.buffer_binds = get_buffer_binds();
    task_attribs_.texture_binds = get_texture_binds();
    task_attribs_.acceleration_structure_binds =
        get_acceleration_structure_binds();
  }

  void generate_serial_kernel(OffloadedStmt *stmt) {
    task_attribs_.name = task_name_;
    task_attribs_.task_type = OffloadedTaskType::serial;
    task_attribs_.advisory_total_num_threads = 1;
    task_attribs_.advisory_num_threads_per_group = 1;
    // The computation for a single work is wrapped inside a function, so that
    // we can do grid-strided loop.
    ir_->start_function(kernel_function_);
    spirv::Value cond =
        ir_->eq(ir_->get_global_invocation_id(0),
                ir_->uint_immediate_number(
                    ir_->u32_type(), 0));  // if (gl_GlobalInvocationID.x > 0)
    spirv::Label then_label = ir_->new_label();
    spirv::Label merge_label = ir_->new_label();
    kernel_return_label_ = merge_label;

    ir_->make_inst(spv::OpSelectionMerge, merge_label,
                   spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, cond, then_label, merge_label);
    ir_->start_label(then_label);

    // serial kernel
    stmt->body->accept(this);

    finish_block(merge_label);
    ir_->start_label(merge_label);
    ir_->make_inst(spv::OpReturn);       // return;
    ir_->make_inst(spv::OpFunctionEnd);  // } Close kernel

    task_attribs_.buffer_binds = get_buffer_binds();
    task_attribs_.texture_binds = get_texture_binds();
    task_attribs_.acceleration_structure_binds =
        get_acceleration_structure_binds();
  }

  void gen_array_range(Stmt *stmt) {
    /* Fix issue 7493
     *
     * Prevent repeated range generation for the same array
     * when loop range has multiple dimensions.
     */
    if (ir_->check_value_existence(stmt->raw_name())) {
      return;
    }
    int num_operands = stmt->num_operands();
    for (int i = 0; i < num_operands; i++) {
      gen_array_range(stmt->operand(i));
    }
    offload_loop_motion_.insert(stmt);
    stmt->accept(this);
  }

  void generate_range_for_kernel(OffloadedStmt *stmt) {
    task_attribs_.name = task_name_;
    task_attribs_.task_type = OffloadedTaskType::range_for;
    task_attribs_.one_to_one = stmt->one_to_one;

    task_attribs_.range_for_attribs = describe_launch_range_for_bounds(*stmt);
    task_attribs_.device_range_dispatch_version =
        task_attribs_.range_for_attribs->supports_device_dispatch() ? 1 : 0;

    ir_->start_function(kernel_function_);
    const std::string total_elems_name("total_elems");
    spirv::Value total_elems;
    spirv::Value begin_expr_value;
    integer_reductions_ = find_integer_reductions(stmt);
    if (stmt->const_begin && stmt->const_end) {
      const int num_elems = static_cast<std::size_t>(stmt->end_value) -
                            static_cast<std::size_t>(stmt->begin_value);
      begin_expr_value = ir_->int_immediate_number(
          ir_->i32_type(), stmt->begin_value, false);  // Named Constant
      total_elems = ir_->int_immediate_number(ir_->i32_type(), num_elems,
                                              false);  // Named Constant
      task_attribs_.advisory_total_num_threads =
          integer_reductions_.slots.empty() ? num_elems : integer_reductions_.grid;
    } else {
      spirv::Value end_expr_value;
      // Each bound can independently be constant, immutable, or a device
      // snapshot produced by an earlier task.
      if (stmt->begin_stmt) {
        gen_array_range(stmt->begin_stmt);
        begin_expr_value = ir_->query_value(stmt->begin_stmt->raw_name());
      } else if (!stmt->const_begin) {
        spirv::Value begin_idx = ir_->make_value(
            spv::OpShiftRightArithmetic, ir_->i32_type(),
            ir_->int_immediate_number(ir_->i32_type(), stmt->begin_offset),
            ir_->int_immediate_number(ir_->i32_type(), 2));
        begin_expr_value = ir_->load_variable(
            ir_->struct_array_access(
                ir_->i32_type(),
                get_buffer_value(BufferType::GlobalTmps, PrimitiveType::i32),
                begin_idx),
            ir_->i32_type());
      } else {
        begin_expr_value = ir_->int_immediate_number(ir_->i32_type(),
                                                     stmt->begin_value, false);
      }
      if (stmt->end_stmt) {
        // Range from args
        gen_array_range(stmt->end_stmt);
        end_expr_value = ir_->query_value(stmt->end_stmt->raw_name());
      } else {
        // Range from gtmp / constant
        if (!stmt->const_end) {
          spirv::Value end_idx = ir_->make_value(
              spv::OpShiftRightArithmetic, ir_->i32_type(),
              ir_->int_immediate_number(ir_->i32_type(), stmt->end_offset),
              ir_->int_immediate_number(ir_->i32_type(), 2));
          end_expr_value = ir_->load_variable(
              ir_->struct_array_access(
                  ir_->i32_type(),
                  get_buffer_value(BufferType::GlobalTmps, PrimitiveType::i32),
                  end_idx),
              ir_->i32_type());
        } else {
          end_expr_value =
              ir_->int_immediate_number(ir_->i32_type(), stmt->end_value, true);
        }
      }
      total_elems = ir_->sub(end_expr_value, begin_expr_value);
      task_attribs_.advisory_total_num_threads = kMaxNumThreadsGridStrideLoop;
    }
    task_attribs_.model_block_size = stmt->host_block_dim;
    if (stmt->host_block_dim)
      model_block_x_ = ir_->workgroup_spec_constant(0);
    task_attribs_.advisory_num_threads_per_group =
        stmt->host_block_dim ? 1 : stmt->block_dim;
    ir_->debug_name(spv::OpName, begin_expr_value, "begin_expr_value");
    ir_->debug_name(spv::OpName, total_elems, total_elems_name);

    spirv::Value begin_ =
        ir_->add(ir_->cast(ir_->i32_type(), ir_->get_global_invocation_id(0)),
                 begin_expr_value);
    ir_->debug_name(spv::OpName, begin_, "begin_");
    spirv::Value end_ = ir_->add(total_elems, begin_expr_value);
    ir_->debug_name(spv::OpName, end_, "end_");
    const std::string total_invocs_name = "total_invocs";
    // For now, |total_invocs_name| is equal to |total_elems|. Once we support
    // dynamic range, they will be different.
    // https://www.khronos.org/opengl/wiki/Compute_Shader#Inputs

    // HLSL & WGSL cross compilers do not support this builtin
    spirv::Value total_invocs = ir_->cast(
        ir_->i32_type(),
        ir_->mul(
            ir_->get_num_work_groups(0),
            model_block_x_.id
                ? model_block_x_
                : ir_->uint_immediate_number(
                      ir_->u32_type(),
                      task_attribs_.advisory_num_threads_per_group, true)));
    /*
    const int group_x = (task_attribs_.advisory_total_num_threads +
                         task_attribs_.advisory_num_threads_per_group - 1) /
                        task_attribs_.advisory_num_threads_per_group;
    spirv::Value total_invocs = ir_->uint_immediate_number(
        ir_->i32_type(), group_x * task_attribs_.advisory_num_threads_per_group,
        false);
        */

    ir_->debug_name(spv::OpName, total_invocs, total_invocs_name);

    // Must get init label after making value(to make sure they are correct)
    spirv::Label init_label = ir_->current_label();
    spirv::Label head_label = ir_->new_label();
    spirv::Label body_label = ir_->new_label();
    spirv::Label continue_label = ir_->new_label();
    spirv::Label merge_label = ir_->new_label();
    ir_->make_inst(spv::OpBranch, head_label);

    // loop head
    ir_->start_label(head_label);
    spirv::PhiValue loop_var = ir_->make_phi(begin_.stype, 2);
    ir_->register_value("ii", loop_var);
    loop_var.set_incoming(0, begin_, init_label);
    // All OpPhi instructions must precede the first ordinary instruction.
    for (auto &r : integer_reductions_.slots) {
      auto dt = r.update->dest->element_type().ptr_removed();
      auto type = ir_->get_primitive_type(dt);
      auto op = r.update->op_type;
      int64_t identity = 0;
      if (op == AtomicOpType::bit_and)
        identity = -1;
      if (op == AtomicOpType::min)
        identity = is_signed(dt) ? INT32_MAX : int64_t(UINT32_MAX);
      if (op == AtomicOpType::max && is_signed(dt))
        identity = INT32_MIN;
      r.accumulator = ir_->make_phi(type, 2);
      r.accumulator.set_incoming(
          0, ir_->int_immediate_number(type, identity), init_label);
    }
    if (!integer_reductions_.slots.empty()) {
      // For an active lane, 0 <= i < end. Test the remaining distance
      // instead of comparing a potentially wrapping next index.
      integer_last_ = ir_->ge(total_invocs, ir_->sub(end_, loop_var));
    }
    spirv::Value loop_cond = ir_->lt(loop_var, end_);
    ir_->make_inst(spv::OpLoopMerge, merge_label, continue_label,
                   spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, loop_cond, body_label,
                   merge_label);

    // loop body
    ir_->start_label(body_label);
    push_loop_control_labels(continue_label, merge_label);

    // loop kernel
    stmt->body->accept(this);
    pop_loop_control_labels();
    finish_block(continue_label);

    // loop continue
    ir_->start_label(continue_label);
    spirv::Value next_value =
        stmt->one_to_one ? end_ : ir_->add(loop_var, total_invocs);
    if (!integer_reductions_.slots.empty() && !stmt->const_end)
      next_value = ir_->select(integer_last_, end_, next_value);
    loop_var.set_incoming(1, next_value, ir_->current_label());
    for (auto &r : integer_reductions_.slots)
      r.accumulator.set_incoming(1, r.partial, ir_->current_label());
    ir_->make_inst(spv::OpBranch, head_label);

    // loop merge
    ir_->start_label(merge_label);

    ir_->make_inst(spv::OpReturn);
    ir_->make_inst(spv::OpFunctionEnd);

    task_attribs_.buffer_binds = get_buffer_binds();
    task_attribs_.texture_binds = get_texture_binds();
    task_attribs_.acceleration_structure_binds =
        get_acceleration_structure_binds();
  }

  void generate_struct_for_kernel(OffloadedStmt *stmt) {
    task_attribs_.name = task_name_;
    task_attribs_.task_type = OffloadedTaskType::struct_for;
    task_attribs_.advisory_total_num_threads = 65536;
    task_attribs_.advisory_num_threads_per_group = 128;

    std::vector<SNode *> path;
    if (stmt->snode != nullptr) {
      for (auto *sn = stmt->snode; sn != nullptr &&
                                   sn->type != SNodeType::root;
           sn = sn->parent) {
        path.push_back(sn);
      }
      std::reverse(path.begin(), path.end());
    }

    bool hash_root_dense_path =
        !path.empty() && path[0]->type == SNodeType::hash;
    for (size_t k = 1; k < path.size(); ++k) {
      hash_root_dense_path =
          hash_root_dense_path && path[k]->type == SNodeType::dense;
    }

    if (hash_root_dense_path) {
      const int root_id = snode_to_root_.at(stmt->snode->id);
      const auto &snode_descs = compiled_structs_[root_id].snode_descriptors;
      const auto &hash_desc = snode_descs.at(path[0]->id);
      size_t suffix_cells = 1;
      for (size_t k = 1; k < path.size(); ++k) {
        suffix_cells *= path[k]->num_cells_per_container;
      }
      const size_t total_cells =
          hash_desc.hash_table_capacity * suffix_cells;
      task_attribs_.advisory_total_num_threads = (int)total_cells;
      task_attribs_.advisory_num_threads_per_group =
          std::min<int>(128, (int)total_cells);
      if (task_attribs_.advisory_num_threads_per_group == 0) {
        task_attribs_.advisory_num_threads_per_group = 1;
      }

      ir_->start_function(kernel_function_);
      auto u32_t = ir_->u32_type();
      auto root_buffer = get_buffer_value(BufferInfo(BufferType::Root, root_id),
                                          PrimitiveType::u32);
      auto gid = ir_->cast(u32_t, ir_->get_global_invocation_id(0));
      auto num_cells_const = ir_->uint_immediate_number(u32_t, total_cells);
      auto hash_base = ir_->uint_immediate_number(
          u32_t, (uint32_t)hash_desc.mem_offset_in_parent_cell);

      spirv::Label in_bounds = ir_->new_label();
      spirv::Label after_bounds = ir_->new_label();
      auto scan_in_bounds = ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                                            gid, num_cells_const);
      auto in_bounds_cond = scan_in_bounds;
      spirv::Value use_active_slots;
      if (hash_has_active_slots(hash_desc) &&
          hash_has_tombstone_count(hash_desc)) {
        auto slots_count_ptr = hash_counter_ptr(
            root_buffer, hash_base, hash_desc.hash_active_slots_count_offset);
        auto active_count_ptr = hash_counter_ptr(
            root_buffer, hash_base, hash_desc.hash_active_count_offset);
        auto tombstone_ptr = hash_counter_ptr(
            root_buffer, hash_base, hash_desc.hash_tombstone_count_offset);
        auto slots_count = ir_->load_variable(slots_count_ptr, u32_t);
        auto active_count = ir_->load_variable(active_count_ptr, u32_t);
        auto tombstones = ir_->load_variable(tombstone_ptr, u32_t);
        auto slots_in_range = ir_->make_value(
            spv::OpULessThanEqual, ir_->bool_type(), slots_count,
            ir_->uint_immediate_number(
                u32_t, static_cast<uint32_t>(hash_desc.hash_table_capacity)));
        auto slots_match_active = ir_->make_value(
            spv::OpIEqual, ir_->bool_type(), slots_count, active_count);
        auto no_tombstones = ir_->make_value(
            spv::OpIEqual, ir_->bool_type(), tombstones,
            ir_->uint_immediate_number(u32_t, 0));
        auto slots_valid = ir_->make_value(
            spv::OpLogicalAnd, ir_->bool_type(), slots_in_range,
            slots_match_active);
        use_active_slots = ir_->make_value(
            spv::OpLogicalAnd, ir_->bool_type(), slots_valid, no_tombstones);
        auto active_total = slots_count;
        if (suffix_cells > 1) {
          active_total = ir_->mul(
              slots_count, ir_->uint_immediate_number(u32_t, suffix_cells));
        }
        auto active_in_bounds = ir_->make_value(
            spv::OpULessThan, ir_->bool_type(), gid, active_total);
        in_bounds_cond = ir_->make_value(
            spv::OpSelect, ir_->bool_type(), use_active_slots,
            active_in_bounds, scan_in_bounds);
      }
      ir_->make_inst(spv::OpSelectionMerge, after_bounds,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, in_bounds_cond, in_bounds,
                     after_bounds);
      ir_->start_label(in_bounds);

      spirv::Value bucket = gid;
      spirv::Value inner = ir_->uint_immediate_number(u32_t, 0);
      if (suffix_cells > 1) {
        bucket = ir_->make_value(
            spv::OpUDiv, u32_t, gid,
            ir_->uint_immediate_number(u32_t, suffix_cells));
        inner = ir_->make_value(
            spv::OpUMod, u32_t, gid,
            ir_->uint_immediate_number(u32_t, suffix_cells));
      }
      if (hash_has_active_slots(hash_desc) &&
          hash_has_tombstone_count(hash_desc)) {
        auto slot_ptr =
            hash_active_slot_ptr(root_buffer, hash_base, hash_desc, bucket);
        auto active_bucket = ir_->load_variable(slot_ptr, u32_t);
        bucket = ir_->make_value(spv::OpSelect, u32_t, use_active_slots,
                                 active_bucket, bucket);
      }
      auto state_ptr = hash_state_ptr(root_buffer, hash_base, hash_desc,
                                      bucket);
      auto state = hash_load_stable_state(state_ptr);
      auto active_cond = ir_->make_value(
          spv::OpIEqual, ir_->bool_type(), state,
          ir_->uint_immediate_number(u32_t, 2));

      spirv::Label active_label = ir_->new_label();
      spirv::Label after_active = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_active,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, active_cond, active_label,
                     after_active);
      ir_->start_label(active_label);

      auto key_ptr = hash_key_ptr(root_buffer, hash_base, hash_desc, bucket);
      auto flat_global = ir_->load_variable(key_ptr, u32_t);
      if (suffix_cells > 1) {
        flat_global = ir_->add(
            ir_->mul(flat_global,
                     ir_->uint_immediate_number(u32_t, suffix_cells)),
            inner);
      }

      ir_->register_value("ii", flat_global);
      stmt->body->accept(this);

      ir_->make_inst(spv::OpBranch, after_active);
      ir_->start_label(after_active);
      ir_->make_inst(spv::OpBranch, after_bounds);
      ir_->start_label(after_bounds);

      ir_->make_inst(spv::OpReturn);
      ir_->make_inst(spv::OpFunctionEnd);

      task_attribs_.buffer_binds = get_buffer_binds();
      task_attribs_.texture_binds = get_texture_binds();
      task_attribs_.acceleration_structure_binds =
          get_acceleration_structure_binds();
      return;
    }

    // The computation for a single work is wrapped inside a function, so that
    // we can do grid-strided loop.
    ir_->start_function(kernel_function_);

    auto listgen_buffer =
        get_buffer_value(BufferType::ListGen, PrimitiveType::u32);
    auto listgen_count_ptr = ir_->struct_array_access(
        ir_->u32_type(), listgen_buffer, ir_->const_i32_zero_);
    auto listgen_count = ir_->load_variable(listgen_count_ptr, ir_->u32_type());

    auto invoc_index = ir_->get_global_invocation_id(0);

    spirv::Label loop_head = ir_->new_label();
    spirv::Label loop_body = ir_->new_label();
    spirv::Label loop_merge = ir_->new_label();

    auto loop_index_var = ir_->alloca_variable(ir_->u32_type());
    ir_->store_variable(loop_index_var, invoc_index);

    ir_->make_inst(spv::OpBranch, loop_head);
    ir_->start_label(loop_head);
    // for (; index < list_size; index += gl_NumWorkGroups.x *
    // gl_WorkGroupSize.x)
    auto loop_index = ir_->load_variable(loop_index_var, ir_->u32_type());
    auto loop_cond = ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                                     loop_index, listgen_count);
    ir_->make_inst(spv::OpLoopMerge, loop_merge, loop_body,
                   spv::LoopControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, loop_cond, loop_body, loop_merge);
    {
      ir_->start_label(loop_body);
      auto listgen_index_ptr = ir_->struct_array_access(
          ir_->u32_type(), listgen_buffer,
          ir_->add(ir_->uint_immediate_number(ir_->u32_type(), 1), loop_index));
      auto listgen_index =
          ir_->load_variable(listgen_index_ptr, ir_->u32_type());

      // kernel
      ir_->register_value("ii", listgen_index);
      stmt->body->accept(this);

      // continue
      spirv::Value total_invocs = ir_->cast(
          ir_->u32_type(),
          ir_->mul(ir_->get_num_work_groups(0),
                   ir_->uint_immediate_number(
                       ir_->u32_type(),
                       task_attribs_.advisory_num_threads_per_group, true)));
      auto next_index = ir_->add(loop_index, total_invocs);
      ir_->store_variable(loop_index_var, next_index);
      ir_->make_inst(spv::OpBranch, loop_head);
    }
    ir_->start_label(loop_merge);

    ir_->make_inst(spv::OpReturn);       // return;
    ir_->make_inst(spv::OpFunctionEnd);  // } Close kernel

    task_attribs_.buffer_binds = get_buffer_binds();
    task_attribs_.texture_binds = get_texture_binds();
    task_attribs_.acceleration_structure_binds =
        get_acceleration_structure_binds();
  }

  // Phase 1b/1c/1d (taichi-forge 0.3.x): SPIR-V codegen for
  // OffloadedTaskType::listgen. Scope:
  //   * Phase 1b/1c: depth-1 bitmasked (parent == root, child == bitmasked).
  //   * Phase 1d:   nested SNode paths consisting of dense/bitmasked nodes,
  //                 e.g. root.dense.bitmasked, root.bitmasked.bitmasked,
  //                 root.bitmasked.dense, etc.
  //
  // A single 32 MiB listgen buffer holds [count, idx0, idx1, ...] of *flat*
  // global cell indices. The struct_for kernel grid-strides over this list
  // and consumes the indices via "ii".
  //
  // The compiler emits one OffloadedStmt(listgen) per non-root SNode along
  // the path (root -> leaf->parent). Only the LAST listgen task in the chain
  // matters: each listgen task overwrites listgen_buffer, and the runtime
  // zero-fills listgen_buffer before every listgen dispatch
  // (taichi/runtime/gfx/runtime.cpp). Intermediate listgen tasks therefore
  // emit a no-op kernel; the final listgen task (whose snode's children are
  // all places, i.e. the leaf-parent) runs the full ancestor-mask AND scan
  // and writes the active flat indices.
  void generate_listgen_kernel(OffloadedStmt *stmt) {
    auto *child_sn = stmt->snode;
    TI_ASSERT(child_sn != nullptr);
    TI_ASSERT(child_sn->parent != nullptr);

    task_attribs_.name = task_name_;
    task_attribs_.task_type = OffloadedTaskType::listgen;

    ir_->start_function(kernel_function_);

    // Build path from the topmost non-root ancestor down to child_sn.
    std::vector<SNode *> path;
    for (auto *sn = child_sn; sn != nullptr && sn->type != SNodeType::root;
         sn = sn->parent) {
      path.push_back(sn);
    }
    std::reverse(path.begin(), path.end());
    TI_ASSERT(!path.empty());

    // Phase 1d/2c handles dense + bitmasked + pointer nodes. G4 adds
    // dynamic. Hash scans physical buckets but emits logical flat keys.
    for (auto *sn : path) {
      bool ok = sn->type == SNodeType::dense ||
                sn->type == SNodeType::bitmasked ||
                sn->type == SNodeType::pointer ||
                sn->type == SNodeType::hash;
#if defined(TI_VULKAN_DYNAMIC)
      ok = ok || (sn->type == SNodeType::dynamic);
#endif
      TI_ERROR_IF(!ok,
                  "SPIR-V listgen for SNode type '{}' is not implemented.",
                  snode_type_name(sn->type));
    }

    const int root_id = snode_to_root_.at(child_sn->id);
    const auto &snode_descs = compiled_structs_[root_id].snode_descriptors;

    // Always reference the listgen buffer so its binding is registered. We
    // need this even for the no-op intermediate kernels so the runtime
    // zero-fill loop can find it (and so dispatch validation passes).
    auto listgen_buffer =
        get_buffer_value(BufferType::ListGen, PrimitiveType::u32);
    (void)listgen_buffer;

    // A listgen task lists active elements of `child_sn` at its own depth in
    // the SNode tree. For Phase 1d we always do the full ancestor-mask AND
    // scan and emit `child_sn`-flat-global-axis indices, regardless of
    // whether `child_sn`'s children are places. The struct_for that
    // ultimately consumes the listgen output binds to the last listgen of
    // its chain, and the runtime zero-fills listgen_buffer before each
    // dispatch (taichi/runtime/gfx/runtime.cpp), so prior listgens in the
    // same chain are simply overwritten.
    const int n = (int)path.size();

    // Fast path for root hash followed only by dense nodes. Non-root hash and
    // mixed sparse paths fall through to the generic path walker below.
    bool hash_root_dense_path = path[0]->type == SNodeType::hash;
    for (int k = 1; k < n; ++k) {
      hash_root_dense_path =
          hash_root_dense_path && path[k]->type == SNodeType::dense;
    }
    if (hash_root_dense_path) {
      const auto &hash_desc = snode_descs.at(path[0]->id);
      size_t suffix_cells = 1;
      for (int k = 1; k < n; ++k) {
        suffix_cells *= path[k]->num_cells_per_container;
      }
      const size_t total_cells =
          hash_desc.hash_table_capacity * suffix_cells;
      task_attribs_.advisory_total_num_threads = (int)total_cells;
      task_attribs_.advisory_num_threads_per_group =
          std::min<int>(128, (int)total_cells);
      if (task_attribs_.advisory_num_threads_per_group == 0) {
        task_attribs_.advisory_num_threads_per_group = 1;
      }

      auto u32_t = ir_->u32_type();
      auto root_buffer = get_buffer_value(BufferInfo(BufferType::Root, root_id),
                                          PrimitiveType::u32);
      auto gid = ir_->cast(u32_t, ir_->get_global_invocation_id(0));
      auto num_cells_const = ir_->uint_immediate_number(u32_t, total_cells);
      auto hash_base = ir_->uint_immediate_number(
          u32_t,
          (uint32_t)hash_desc.mem_offset_in_parent_cell);

      spirv::Label in_bounds = ir_->new_label();
      spirv::Label after_bounds = ir_->new_label();
      auto scan_in_bounds = ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                                            gid, num_cells_const);
      auto in_bounds_cond = scan_in_bounds;
      spirv::Value use_active_slots;
      if (hash_has_active_slots(hash_desc) &&
          hash_has_tombstone_count(hash_desc)) {
        auto slots_count_ptr = hash_counter_ptr(
            root_buffer, hash_base, hash_desc.hash_active_slots_count_offset);
        auto active_count_ptr = hash_counter_ptr(
            root_buffer, hash_base, hash_desc.hash_active_count_offset);
        auto tombstone_ptr = hash_counter_ptr(
            root_buffer, hash_base, hash_desc.hash_tombstone_count_offset);
        auto slots_count = ir_->load_variable(slots_count_ptr, u32_t);
        auto active_count = ir_->load_variable(active_count_ptr, u32_t);
        auto tombstones = ir_->load_variable(tombstone_ptr, u32_t);
        auto slots_in_range = ir_->make_value(
            spv::OpULessThanEqual, ir_->bool_type(), slots_count,
            ir_->uint_immediate_number(
                u32_t, static_cast<uint32_t>(hash_desc.hash_table_capacity)));
        auto slots_match_active = ir_->make_value(
            spv::OpIEqual, ir_->bool_type(), slots_count, active_count);
        auto no_tombstones = ir_->make_value(
            spv::OpIEqual, ir_->bool_type(), tombstones,
            ir_->uint_immediate_number(u32_t, 0));
        auto slots_valid = ir_->make_value(
            spv::OpLogicalAnd, ir_->bool_type(), slots_in_range,
            slots_match_active);
        use_active_slots = ir_->make_value(
            spv::OpLogicalAnd, ir_->bool_type(), slots_valid, no_tombstones);
        auto active_total = slots_count;
        if (suffix_cells > 1) {
          active_total = ir_->mul(
              slots_count, ir_->uint_immediate_number(u32_t, suffix_cells));
        }
        auto active_in_bounds = ir_->make_value(
            spv::OpULessThan, ir_->bool_type(), gid, active_total);
        in_bounds_cond = ir_->make_value(
            spv::OpSelect, ir_->bool_type(), use_active_slots,
            active_in_bounds, scan_in_bounds);
      }
      ir_->make_inst(spv::OpSelectionMerge, after_bounds,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, in_bounds_cond, in_bounds,
                     after_bounds);
      ir_->start_label(in_bounds);

      spirv::Value bucket = gid;
      spirv::Value inner = ir_->uint_immediate_number(u32_t, 0);
      if (suffix_cells > 1) {
        bucket = ir_->make_value(
            spv::OpUDiv, u32_t, gid,
            ir_->uint_immediate_number(u32_t, suffix_cells));
        inner = ir_->make_value(
            spv::OpUMod, u32_t, gid,
            ir_->uint_immediate_number(u32_t, suffix_cells));
      }
      if (hash_has_active_slots(hash_desc) &&
          hash_has_tombstone_count(hash_desc)) {
        auto slot_ptr =
            hash_active_slot_ptr(root_buffer, hash_base, hash_desc, bucket);
        auto active_bucket = ir_->load_variable(slot_ptr, u32_t);
        bucket = ir_->make_value(spv::OpSelect, u32_t, use_active_slots,
                                 active_bucket, bucket);
      }
      auto state_ptr = hash_state_ptr(root_buffer, hash_base, hash_desc,
                                      bucket);
      auto state = hash_load_stable_state(state_ptr);
      auto active_cond = ir_->make_value(
          spv::OpIEqual, ir_->bool_type(), state,
          ir_->uint_immediate_number(u32_t, 2));

      spirv::Label active_label = ir_->new_label();
      spirv::Label after_active = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_active,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, active_cond, active_label,
                     after_active);
      ir_->start_label(active_label);

      auto key_ptr = hash_key_ptr(root_buffer, hash_base, hash_desc, bucket);
      auto flat_global = ir_->load_variable(key_ptr, u32_t);
      if (suffix_cells > 1) {
        flat_global = ir_->add(
            ir_->mul(flat_global,
                     ir_->uint_immediate_number(u32_t, suffix_cells)),
            inner);
      }
      auto count_ptr = ir_->struct_array_access(u32_t, listgen_buffer,
                                                ir_->const_i32_zero_);
      auto slot = ir_->make_value(spv::OpAtomicIAdd, u32_t, count_ptr,
                                  /*scope=*/ir_->const_i32_one_,
                                  /*semantics=*/ir_->const_i32_zero_,
                                  ir_->uint_immediate_number(u32_t, 1));
      auto idx_in_buffer =
          ir_->add(slot, ir_->uint_immediate_number(u32_t, 1));
      auto idx_ptr =
          ir_->struct_array_access(u32_t, listgen_buffer, idx_in_buffer);
      ir_->store_variable(idx_ptr, flat_global);
      ir_->make_inst(spv::OpBranch, after_active);
      ir_->start_label(after_active);
      ir_->make_inst(spv::OpBranch, after_bounds);
      ir_->start_label(after_bounds);

      ir_->make_inst(spv::OpReturn);
      ir_->make_inst(spv::OpFunctionEnd);

      task_attribs_.buffer_binds = get_buffer_binds();
      task_attribs_.texture_binds = get_texture_binds();
      task_attribs_.acceleration_structure_binds =
          get_acceleration_structure_binds();
      return;
    }

    // ----- Full scan over path -----
    size_t total_cells = 1;
    auto scan_extent = [&](SNode *sn) -> size_t {
      const auto &desc = snode_descs.at(sn->id);
      if (sn->type == SNodeType::hash) {
        return desc.hash_table_capacity;
      }
      return sn->num_cells_per_container;
    };
    for (auto *sn : path) total_cells *= scan_extent(sn);

    // A fixed dispatch walks the actual slot table, ignoring its optional
    // dimension trailer. The number of slots need not match the witness.
    const auto layout = grid_layout(path.front());
    const bool variable_block = n > 1 && !layout.blocks.empty();
    const bool runtime_axes = layout.pointer_axes || variable_block;
    constexpr int grid_stride = 32 * 128;
    task_attribs_.advisory_total_num_threads =
        runtime_axes ? grid_stride : (int)total_cells;
    task_attribs_.advisory_num_threads_per_group =
        std::min(128, task_attribs_.advisory_total_num_threads);
    if (task_attribs_.advisory_num_threads_per_group == 0) {
      task_attribs_.advisory_num_threads_per_group = 1;
    }

    auto u32_t = ir_->u32_type();

    // Descending through a pointer may switch subsequent slot/mask/length
    // reads from the root allocation to that pointer's independent pool.
    // Track the address space without declaring its descriptor yet. A pointer
    // followed only by dense nodes never reads its payload pool during listgen;
    // declaring that pool here leaves a stale binding after SPIR-V DCE.
    std::vector<BufferInfo> level_buffers(
        (size_t)n, BufferInfo(BufferType::Root, root_id));
    {
      BufferInfo cur(BufferType::Root, root_id);
      for (int k = 0; k < n; ++k) {
        level_buffers[(size_t)k] = cur;
        if (path[k]->type == SNodeType::pointer) {
          const auto &c =
              compiled_structs_[root_id].pointer_contracts.at(path[k]->id);
          if (c.pool_buffer_binding_id >= 0) {
            cur = BufferInfo(BufferType::NodeAllocatorPool,
                             c.pool_buffer_binding_id);
          }
        }
      }
    }
    auto level_buffer = [&](int k) {
      return get_buffer_value(level_buffers[(size_t)k], PrimitiveType::u32);
    };

    auto gid = ir_->cast(u32_t, ir_->get_global_invocation_id(0));
    auto limit = ir_->uint_immediate_number(u32_t, total_cells);
    spirv::Label head, next;
    spirv::Value cursor;
    if (runtime_axes) {
      auto slots = ir_->grid_buffer_length(level_buffer(0));
      if (auto words = layout.words)
        slots = ir_->sub(slots, ir_->uint_immediate_number(u32_t, words));
      if (variable_block) {
        limit = slots;
        for (int k = 1; k < n; ++k)
          limit = ir_->mul(limit, block_cells(path[k]));
      } else {
        limit = ir_->mul(slots, ir_->uint_immediate_number(
            u32_t, total_cells / scan_extent(path.front())));
      }
      cursor = ir_->alloca_variable(u32_t);
      ir_->store_variable(cursor, gid);
      head = ir_->new_label();
      next = ir_->new_label();
      ir_->make_inst(spv::OpBranch, head);
      ir_->start_label(head);
      gid = ir_->load_variable(cursor, u32_t);
    }

    // if (gid < total_cells) { ... }
    spirv::Label in_bounds = ir_->new_label();
    spirv::Label after_bounds = ir_->new_label();
    auto in_bounds_cond = ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                                          gid, limit);
    if (runtime_axes)
      ir_->make_inst(spv::OpLoopMerge, after_bounds, next, spv::LoopControlMaskNone);
    else
      ir_->make_inst(spv::OpSelectionMerge, after_bounds,
                     spv::SelectionControlMaskNone);
    ir_->make_inst(spv::OpBranchConditional, in_bounds_cond, in_bounds,
                   after_bounds);
    ir_->start_label(in_bounds);

    // Decode per-level cell index: i_path[k] = (gid / acc[k]) % shape[k]
    // with acc[n-1] = 1 and acc[k] = acc[k+1] * shape[k+1] (row-major).
    std::vector<size_t> shape(n), acc(n);
    for (int k = 0; k < n; ++k) {
      shape[k] = scan_extent(path[k]);
    }
    acc[n - 1] = 1;
    for (int k = n - 2; k >= 0; --k) acc[k] = acc[k + 1] * shape[k + 1];

    std::vector<spirv::Value> i_path(n);
    if (variable_block) {
      auto flat = gid;
      for (int k = n - 1; k > 0; --k) {
        const auto count = block_cells(path[k]);
        i_path[k] = ir_->make_value(spv::OpUMod, u32_t, flat, count);
        flat = ir_->make_value(spv::OpUDiv, u32_t, flat, count);
      }
      i_path[0] = flat;
    }
    for (int k = 0; !variable_block && k < n; ++k) {
      if (shape[k] == 1 && !(runtime_axes && k == 0)) {
        // Single-cell container -- index is always 0. Forcing the constant
        // here matters because the mod-by-1 elision would otherwise leak
        // bits from `gid` into bit-position / word-index math downstream.
        i_path[k] = ir_->uint_immediate_number(u32_t, 0);
        continue;
      }
      spirv::Value v = gid;
      if (acc[k] > 1) {
        v = ir_->make_value(spv::OpUDiv, u32_t, v,
                            ir_->uint_immediate_number(u32_t, acc[k]));
      }
      if (!runtime_axes || k != 0)
        v = ir_->make_value(spv::OpUMod, u32_t, v,
                            ir_->uint_immediate_number(u32_t, shape[k]));
      i_path[k] = v;
    }
    std::vector<spirv::Value> coord_path = i_path;

    // Walk path computing the running container address and ANDing every
    // bitmasked ancestor's active bit.
    //
    // addr starts at path[0].mem_offset_in_parent_cell, since root has a
    // single cell at offset 0 and path[0] is a child of root.
    //
    // For each step k:
    //   * if path[k] is bitmasked, mask_area = addr + cell_stride * num_cells
    //     and check bit (i_path[k] >> 5) word, (i_path[k] & 31) bit.
    //   * if k < n-1, advance:
    //       addr = addr + i_path[k] * cell_stride
    //                   + path[k+1].mem_offset_in_parent_cell
    spirv::Value addr = ir_->uint_immediate_number(
        u32_t,
        (uint32_t)snode_descs.at(path[0]->id).mem_offset_in_parent_cell);

    spirv::Value active = ir_->uint_immediate_number(u32_t, 1);

    for (int k = 0; k < n; ++k) {
      const auto &desc_k = snode_descs.at(path[k]->id);
      // Pointer slot lookup is computed once per level when path[k] is a
      // pointer; reused both for the active-mask AND and for the next-
      // level addr advance.
      spirv::Value pointer_effective_slot;  // (slot == 0) ? 0 : slot - 1
      bool path_k_is_pointer = (path[k]->type == SNodeType::pointer);
      bool path_k_is_hash = (path[k]->type == SNodeType::hash);
      if (path_k_is_hash) {
        auto state_ptr =
            hash_state_ptr(level_buffer(k), addr, desc_k, i_path[k]);
        auto state = hash_load_stable_state(state_ptr);
        auto occupied = ir_->make_value(
            spv::OpIEqual, ir_->bool_type(), state,
            ir_->uint_immediate_number(u32_t, 2));
        auto bit = ir_->make_value(
            spv::OpSelect, u32_t, occupied,
            ir_->uint_immediate_number(u32_t, 1),
            ir_->uint_immediate_number(u32_t, 0));
        active = ir_->make_value(spv::OpBitwiseAnd, u32_t, active, bit);
        auto key_ptr =
            hash_key_ptr(level_buffer(k), addr, desc_k, i_path[k]);
        coord_path[k] = ir_->load_variable(key_ptr, u32_t);
      } else if (path_k_is_pointer) {
        // slot_byte_addr = addr + 4 * i_path[k]
        auto slot_byte_off = ir_->make_value(
            spv::OpShiftLeftLogical, u32_t, i_path[k],
            ir_->uint_immediate_number(u32_t, 2));
        auto slot_byte_addr = ir_->add(addr, slot_byte_off);
        auto slot_word_idx = ir_->make_value(
            spv::OpShiftRightLogical, u32_t, slot_byte_addr,
            ir_->uint_immediate_number(u32_t, 2));
        auto slot_ptr =
            ir_->struct_array_access(u32_t, level_buffer(k), slot_word_idx);
        auto slot_value = ir_->load_variable(slot_ptr, u32_t);
        // active &= (slot != 0)
        auto is_zero = ir_->make_value(
            spv::OpIEqual, ir_->bool_type(), slot_value,
            ir_->uint_immediate_number(u32_t, 0));
        auto bit = ir_->make_value(
            spv::OpSelect, u32_t, is_zero,
            ir_->uint_immediate_number(u32_t, 0),
            ir_->uint_immediate_number(u32_t, 1));
        active = ir_->make_value(spv::OpBitwiseAnd, u32_t, active, bit);
        if (variable_block) {
          addr = block_address(path[k], slot_value);
          continue;
        }
        // effective_slot = (slot == 0) ? 0 : slot - 1; clamp avoids OOB on
        // inactive cells (the `active` bit will gate the listgen write).
        auto slot_minus_one =
            ir_->sub(slot_value, ir_->uint_immediate_number(u32_t, 1));
        pointer_effective_slot = ir_->make_value(
            spv::OpSelect, u32_t, is_zero,
            ir_->uint_immediate_number(u32_t, 0), slot_minus_one);
      } else if (path[k]->type == SNodeType::bitmasked) {
        auto mask_area = ir_->add(addr, mask_offset(desc_k));
        auto word_idx = ir_->make_value(
            spv::OpShiftRightLogical, u32_t, i_path[k],
            ir_->uint_immediate_number(u32_t, 5));
        auto word_byte_offset = ir_->make_value(
            spv::OpShiftLeftLogical, u32_t, word_idx,
            ir_->uint_immediate_number(u32_t, 2));
        auto word_byte_addr = ir_->add(mask_area, word_byte_offset);
        auto word_u32_idx = ir_->make_value(
            spv::OpShiftRightLogical, u32_t, word_byte_addr,
            ir_->uint_immediate_number(u32_t, 2));
        auto word_ptr =
            ir_->struct_array_access(u32_t, level_buffer(k), word_u32_idx);
        auto mask_word = ir_->load_variable(word_ptr, u32_t);
        auto bit_idx = ir_->make_value(
            spv::OpBitwiseAnd, u32_t, i_path[k],
            ir_->uint_immediate_number(u32_t, 31));
        auto shifted = ir_->make_value(spv::OpShiftRightLogical, u32_t,
                                       mask_word, bit_idx);
        auto bit = ir_->make_value(spv::OpBitwiseAnd, u32_t, shifted,
                                   ir_->uint_immediate_number(u32_t, 1));
        active = ir_->make_value(spv::OpBitwiseAnd, u32_t, active, bit);
      }
#if defined(TI_VULKAN_DYNAMIC)
      else if (path[k]->type == SNodeType::dynamic) {
        // active &= (i_path[k] < atomicLoad(length))
        auto len_byte_off = ir_->add(
            addr,
            ir_->uint_immediate_number(
                u32_t,
                (uint32_t)desc_k.dynamic_length_offset_in_container));
        auto len_word_idx = ir_->make_value(
            spv::OpShiftRightLogical, u32_t, len_byte_off,
            ir_->uint_immediate_number(u32_t, 2));
        auto len_ptr =
            ir_->struct_array_access(u32_t, level_buffer(k), len_word_idx);
        auto len_val = ir_->make_value(
            spv::OpAtomicLoad, u32_t, len_ptr,
            /*scope=*/ir_->const_i32_one_,
            /*semantics=*/ir_->const_i32_zero_);
        auto in_range = ir_->make_value(spv::OpULessThan, ir_->bool_type(),
                                        i_path[k], len_val);
        auto bit = ir_->make_value(
            spv::OpSelect, u32_t, in_range,
            ir_->uint_immediate_number(u32_t, 1),
            ir_->uint_immediate_number(u32_t, 0));
        active = ir_->make_value(spv::OpBitwiseAnd, u32_t, active, bit);
      }
#endif

      if (k < n - 1) {
        auto cell_stride_v = cell_stride(desc_k);
        if (path_k_is_pointer) {
          // Pool jump: addr = pool_offset + effective_slot * cell_stride.
          // The pointer SNode has a single child whose mem_offset is 0 in
          // the pool entry, so we add path[k+1].mem_offset for symmetry
          // with the dense path (in practice this is 0 today).
          // 路线 B B-1：通过 contract 读取 pool 偏移。
          const auto &contract_k =
              compiled_structs_[root_id].pointer_contracts.at(path[k]->id);
          auto pool_offset_v = ir_->uint_immediate_number(
              u32_t, contract_k.pool_data_offset);
          auto step = ir_->mul(pointer_effective_slot, cell_stride_v);
          addr = ir_->add(pool_offset_v, step);
          addr = ir_->add(
              addr,
              ir_->uint_immediate_number(
                  u32_t, (uint32_t)snode_descs.at(path[k + 1]->id)
                             .mem_offset_in_parent_cell));
          continue;
        }
        if (path_k_is_hash) {
          addr = hash_resolve_payload_byte_offset(
              level_buffer(k), addr, desc_k, i_path[k],
              /*do_activate=*/false);
          addr = ir_->add(
              addr,
              ir_->uint_immediate_number(
                  u32_t, (uint32_t)snode_descs.at(path[k + 1]->id)
                             .mem_offset_in_parent_cell));
          continue;
        }
        auto step = ir_->mul(i_path[k], cell_stride_v);
        addr = ir_->add(addr, step);
        addr = ir_->add(
            addr,
            ir_->uint_immediate_number(
                u32_t, (uint32_t)snode_descs.at(path[k + 1]->id)
                           .mem_offset_in_parent_cell));
      }
    }

    auto active_cond = ir_->make_value(spv::OpUGreaterThan, ir_->bool_type(),
                                       active,
                                       ir_->uint_immediate_number(u32_t, 0));

    // §16.12 (S2, 2026-05-05): factor flat_global computation so the
    // legacy path and the new subgroup-ballot path can share it. The
    // lambda emits the same SPIR-V instructions in the same order as
    // before — when the ballot flag is OFF the legacy branch below is
    // byte-equivalent to the pre-§16.12 emission (modulo cache-key
    // changes which already invalidate old artifacts).
    auto compute_flat_global = [&]() -> spirv::Value {
      if ((layout.pointer_axes >> 1) || variable_block) {
        // grid_coordinate() decodes local *logical* indices. Most layouts
        // already scan that order, but hash buckets must become their keys.
        if (std::none_of(path.begin(), path.end(), [](const SNode *sn) {
              return sn->type == SNodeType::hash;
            }))
          return gid;
        auto flat = coord_path.front();
        for (int k = 1; k < n; ++k) {
          const auto extent = ir_->uint_immediate_number(
              u32_t, path[k]->num_cells_per_container);
          flat = ir_->add(ir_->mul(flat, extent), coord_path[k]);
        }
        return flat;
      }
      bool path_active[taichi_max_num_indices] = {};
      for (int kk = 0; kk < n; ++kk) {
        for (int a = 0; a < taichi_max_num_indices; ++a) {
          if (path[kk]->extractors[a].active) path_active[a] = true;
        }
      }
      std::vector<spirv::Value> global_axis(taichi_max_num_indices);
      for (int a = 0; a < taichi_max_num_indices; ++a) {
        global_axis[a] = ir_->uint_immediate_number(u32_t, 0);
      }
      for (int k = 0; k < n; ++k) {
        for (int a = 0; a < taichi_max_num_indices; ++a) {
          if (!path[k]->extractors[a].active) continue;
          int local_acc = path[k]->extractors[a].acc_shape;
          int local_shape = path[k]->extractors[a].shape;
          // A singleton axis contributes zero even when another axis
          // gives this level a nonzero flat index. The leading pointer
          // dimension may be a size-one witness for a larger binding.
          if (local_shape == 1 && !(runtime_axes && k == 0 && a == 0))
            continue;
          spirv::Value local = coord_path[k];
          if (local_acc > 1) {
            local = ir_->make_value(
                spv::OpUDiv, u32_t, local,
                ir_->uint_immediate_number(u32_t, local_acc));
          }
          if (local_shape > 1 && !(runtime_axes && k == 0 && a == 0)) {
            local = ir_->make_value(
                spv::OpUMod, u32_t, local,
                ir_->uint_immediate_number(u32_t, local_shape));
          }
          int desc_prod = 1;
          for (int kk = k + 1; kk < n; ++kk) {
            if (path[kk]->extractors[a].active)
              desc_prod *= path[kk]->extractors[a].shape;
          }
          if (desc_prod > 1) {
            local = ir_->mul(
                local, ir_->uint_immediate_number(u32_t, desc_prod));
          }
          global_axis[a] = ir_->add(global_axis[a], local);
        }
      }
      spirv::Value fg = ir_->uint_immediate_number(u32_t, 0);
      for (int a = 0; a < taichi_max_num_indices; ++a) {
        if (!path_active[a]) continue;
        int axis_acc = 1;
        for (int aa = a + 1; aa < taichi_max_num_indices; ++aa) {
          if (path_active[aa])
            axis_acc *=
                (int)child_sn->extractors[aa].num_elements_from_root;
        }
        spirv::Value contrib = global_axis[a];
        if (axis_acc > 1) {
          contrib = ir_->mul(
              contrib, ir_->uint_immediate_number(u32_t, axis_acc));
        }
        fg = ir_->add(fg, contrib);
      }
      return fg;
    };

    // Belt-and-suspenders: the ballot path requires both the
    // CompileConfig opt-in AND a device that exposes the subgroup
    // ballot capability. Otherwise fall through to the legacy
    // per-thread atomic.
    const bool use_ballot = listgen_subgroup_ballot_ &&
                            caps_->get(DeviceCapability::spirv_has_subgroup_ballot);

    if (use_ballot) {
      // §16.12 (S2): subgroup-ballot aggregated atomic.
      //
      // Replace the per-active-thread `OpAtomicIAdd(count,1); store at slot`
      // with one atomic per subgroup that reserves a contiguous range of
      // `popcount(ballot)` slots. Each active lane then writes at
      // base + lane's exclusive prefix popcount within the ballot.
      //
      // Correctness key: OpGroupNonUniformElect and
      // OpGroupNonUniformBroadcastFirst both target the lowest-id active
      // lane in the dynamic instance, so the leader (which performs the
      // atomic) and the broadcast source are the same lane. A function-
      // scope OpVariable `base_var` carries the leader's atomic result
      // through the merge block; non-leader lanes' base_var values are
      // initialized to 0 but discarded by BroadcastFirst.
      //
      // Atomic count: was N atomics (one per active lane in subgroup);
      // now 1 atomic per non-empty ballot. ~32-64x reduction in
      // contention on listgen_buffer[0] for dense subgroups.

      auto flat_global = compute_flat_global();

      auto base_var = ir_->alloca_variable(u32_t);
      ir_->store_variable(base_var, ir_->uint_immediate_number(u32_t, 0));

      auto subgroup_scope =
          ir_->int_immediate_number(ir_->i32_type(), spv::ScopeSubgroup);

      // ballot = OpGroupNonUniformBallot(Subgroup, active_cond)  -> uvec4
      auto ballot = ir_->make_value(spv::OpGroupNonUniformBallot,
                                    ir_->v4_uint_type(), subgroup_scope,
                                    active_cond);

      // total = popcount over whole subgroup ballot (Reduce)
      auto total = ir_->make_value(
          spv::OpGroupNonUniformBallotBitCount, u32_t, subgroup_scope,
          spv::GroupOperationReduce, ballot);
      // local_offset = exclusive-scan popcount within ballot for this lane
      auto local_offset = ir_->make_value(
          spv::OpGroupNonUniformBallotBitCount, u32_t, subgroup_scope,
          spv::GroupOperationExclusiveScan, ballot);
      // is_leader = true on the lowest-id active lane in the subgroup
      auto is_leader = ir_->make_value(spv::OpGroupNonUniformElect,
                                       ir_->bool_type(), subgroup_scope);
      auto total_nonzero = ir_->make_value(
          spv::OpUGreaterThan, ir_->bool_type(), total,
          ir_->uint_immediate_number(u32_t, 0));
      auto leader_does_atomic = ir_->make_value(
          spv::OpLogicalAnd, ir_->bool_type(), is_leader, total_nonzero);

      spirv::Label leader_label = ir_->new_label();
      spirv::Label after_leader = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_leader,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, leader_does_atomic,
                     leader_label, after_leader);
      ir_->start_label(leader_label);
      auto count_ptr = ir_->struct_array_access(u32_t, listgen_buffer,
                                                ir_->const_i32_zero_);
      auto leader_base = ir_->make_value(
          spv::OpAtomicIAdd, u32_t, count_ptr,
          /*scope=*/ir_->const_i32_one_,
          /*semantics=*/ir_->const_i32_zero_, total);
      ir_->store_variable(base_var, leader_base);
      ir_->make_inst(spv::OpBranch, after_leader);
      ir_->start_label(after_leader);

      // Broadcast leader's stored base to all subgroup lanes.
      auto local_base_loaded = ir_->load_variable(base_var, u32_t);
      auto base = ir_->make_value(spv::OpGroupNonUniformBroadcastFirst,
                                  u32_t, subgroup_scope, local_base_loaded);

      // Active lanes write at base + local_offset (+1 for header word).
      spirv::Label write_label = ir_->new_label();
      spirv::Label after_write = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_write,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, active_cond, write_label,
                     after_write);
      ir_->start_label(write_label);
      auto idx_in_buffer = ir_->add(
          ir_->add(base, local_offset),
          ir_->uint_immediate_number(u32_t, 1));
      auto idx_ptr =
          ir_->struct_array_access(u32_t, listgen_buffer, idx_in_buffer);
      ir_->store_variable(idx_ptr, flat_global);
      ir_->make_inst(spv::OpBranch, after_write);
      ir_->start_label(after_write);
    } else {
      // Legacy path: byte-identical to pre-§16.12 (modulo cache-key
      // shifts already accounted for).
      spirv::Label active_label = ir_->new_label();
      spirv::Label after_active = ir_->new_label();
      ir_->make_inst(spv::OpSelectionMerge, after_active,
                     spv::SelectionControlMaskNone);
      ir_->make_inst(spv::OpBranchConditional, active_cond, active_label,
                     after_active);
      ir_->start_label(active_label);

      auto flat_global = compute_flat_global();

      // slot = atomicAdd(listgen_buffer[0], 1); listgen_buffer[1+slot] = flat_global
      auto count_ptr = ir_->struct_array_access(u32_t, listgen_buffer,
                                                ir_->const_i32_zero_);
      auto slot = ir_->make_value(spv::OpAtomicIAdd, u32_t, count_ptr,
                                  /*scope=*/ir_->const_i32_one_,
                                  /*semantics=*/ir_->const_i32_zero_,
                                  ir_->uint_immediate_number(u32_t, 1));
      auto idx_in_buffer =
          ir_->add(slot, ir_->uint_immediate_number(u32_t, 1));
      auto idx_ptr =
          ir_->struct_array_access(u32_t, listgen_buffer, idx_in_buffer);
      ir_->store_variable(idx_ptr, flat_global);

      ir_->make_inst(spv::OpBranch, after_active);
      ir_->start_label(after_active);
    }
    if (runtime_axes) {
      ir_->make_inst(spv::OpBranch, next);
      ir_->start_label(next);
      ir_->store_variable(cursor, ir_->add(gid, ir_->uint_immediate_number(u32_t, grid_stride)));
      ir_->make_inst(spv::OpBranch, head);
    } else {
      ir_->make_inst(spv::OpBranch, after_bounds);
    }
    ir_->start_label(after_bounds);

    ir_->make_inst(spv::OpReturn);
    ir_->make_inst(spv::OpFunctionEnd);

    task_attribs_.buffer_binds = get_buffer_binds();
    task_attribs_.texture_binds = get_texture_binds();
    task_attribs_.acceleration_structure_binds =
        get_acceleration_structure_binds();
  }

  // -----------------------------------------------------------------
  // G9.2 / G9.3a (2026-04-30): bit-pointer load / store helpers.
  //
  // A "bit-pointer" stmt is one whose ret_type is
  // PointerType{is_bit_pointer=true}.  Today (G9.2) this is produced
  // exclusively by SNodeLookupStmt for SNodeType::quant_array and
  // forwarded by GetChStmt for the quant `place` child.  The byte
  // address of the containing physical word lives in the standard
  // SSA register keyed by `stmt->raw_name()`; the bit offset within
  // that word is tracked separately in `bit_ptr_bit_offsets_`.
  //
  // Only QuantIntType / QuantFixedType pointees are supported in this
  // iteration.  QuantFloatType requires a BitStructType parent (shared
  // exponent), which lives behind G9.3b (BitStructStoreStmt SPIR-V
  // visitor) -- not implemented here.
  // -----------------------------------------------------------------

  // Resolve the GetChStmt that produced `bit_ptr_stmt` so we can recover
  // the parent SNode's physical_type.
  const GetChStmt *find_bit_ptr_get_ch(const Stmt *bit_ptr_stmt) {
    auto *get_ch = bit_ptr_stmt->cast<GetChStmt>();
    TI_ASSERT_INFO(get_ch != nullptr,
                   "bit-pointer source must be a GetChStmt (got {})",
                   bit_ptr_stmt->name());
    return get_ch;
  }

  // Look up the bit offset SSA value associated with a bit-pointer stmt.
  // Walks back through GetChStmt forwarding to the SNodeLookupStmt that
  // produced the offset.
  spirv::Value query_bit_offset(const Stmt *bit_ptr_stmt) {
    const Stmt *cur = bit_ptr_stmt;
    while (cur != nullptr) {
      auto it = bit_ptr_bit_offsets_.find(cur);
      if (it != bit_ptr_bit_offsets_.end()) {
        return it->second;
      }
      // Walk through forwarding GetChStmt -> input_ptr (parent
      // SNodeLookupStmt or another GetChStmt).
      if (auto *gc = cur->cast<GetChStmt>()) {
        cur = gc->input_ptr;
        continue;
      }
      break;
    }
    TI_ERROR("query_bit_offset: no bit offset registered for {}",
             bit_ptr_stmt->name());
    return ir_->const_i32_zero_;
  }

  spirv::Value unpack_quantized_word(const Stmt *pointer,
                                     DataType physical_type,
                                     spirv::Value word) {
    auto physical_uint = word.stype;
    auto bit_offset = query_bit_offset(pointer);
    auto *pointee = pointer->ret_type->as<PointerType>()->get_pointee_type();
    auto extract_integer = [&](QuantIntType *integer) {
      const int bits = integer->get_num_bits();
      spirv::Value value;
      if (data_type_bits(physical_type) == 64) {
        // Core Vulkan bit-field extraction only accepts a 32-bit base.
        // Move the field's high bit to bit 63, then extend it down to bit 0.
        // Both shifts are in [0, 63], including a full-width field.
        auto right = ir_->uint_immediate_number(ir_->u32_type(), 64 - bits);
        auto left = ir_->sub(right, ir_->cast(ir_->u32_type(), bit_offset));
        auto aligned = ir_->make_value(spv::OpShiftLeftLogical, physical_uint,
                                       word, left);
        value = ir_->make_value(integer->get_is_signed()
                                    ? spv::OpShiftRightArithmetic
                                    : spv::OpShiftRightLogical,
                                physical_uint, aligned, right);
      } else {
        auto count = ir_->uint_immediate_number(ir_->u32_type(), bits);
        value = ir_->make_value(integer->get_is_signed()
                                    ? spv::OpBitFieldSExtract
                                    : spv::OpBitFieldUExtract,
                                physical_uint, word, bit_offset, count);
      }
      if (integer->get_is_signed()) {
        // Preserve sign before converting to a wider compute type.
        auto signed_type = ir_->get_primitive_type(
            data_type_bits(physical_type) == 64 ? PrimitiveType::i64
                                                : PrimitiveType::i32);
        value = ir_->make_value(spv::OpBitcast, signed_type, value);
      }
      return ir_->cast(ir_->get_primitive_type(integer->get_compute_type()),
                       value);
    };
    if (auto *integer = pointee->cast<QuantIntType>()) {
      return extract_integer(integer);
    }
    auto *fixed = pointee->cast<QuantFixedType>();
    TI_ASSERT_INFO(fixed != nullptr, "Unsupported quantized bit-pointer type");
    auto digits = extract_integer(fixed->get_digits_type()->as<QuantIntType>());
    auto compute_type = ir_->get_primitive_type(fixed->get_compute_type());
    auto value = ir_->cast(compute_type, digits);
    auto scale = ir_->float_immediate_number(compute_type, fixed->get_scale());
    return ir_->make_value(spv::OpFMul, compute_type, value, scale);
  }

  void emit_bit_pointer_load(GlobalLoadStmt *stmt) {
    TI_ERROR_IF(
        !is_extension_supported(Arch::vulkan, Extension::quant),
        "quant load on Vulkan SPIR-V backend requires the experimental "
        "gate (ti.init(vulkan_quant_experimental=True) or env var "
        "TI_VULKAN_QUANT=1).");
    auto *get_ch = find_bit_ptr_get_ch(stmt->src);
    DataType physical_type;
    if (get_ch->input_snode->type == SNodeType::quant_array) {
      physical_type =
          get_ch->input_snode->dt->as<QuantArrayType>()->get_physical_type();
    } else if (get_ch->input_snode->type == SNodeType::bit_struct) {
      physical_type =
          get_ch->input_snode->dt->as<BitStructType>()->get_physical_type();
    } else {
      TI_NOT_IMPLEMENTED;
    }
    SType phys_uint_stype =
        ir_->get_primitive_type(ir_->get_taichi_uint_type(physical_type));

    // Load the physical word as the unsigned variant (so OpBitFieldUExtract
    // / OpBitFieldSExtract have a clean unsigned base; for f32/f64 storage
    // the at_buffer + load_variable pattern is identical to the existing
    // load_buffer path with `ti_buffer_type` = physical uint).
    auto buf_ptr = at_buffer(stmt->src, ir_->get_taichi_uint_type(physical_type));
    spirv::Value phys_uval = ir_->load_variable(buf_ptr, phys_uint_stype);

    ir_->register_value(stmt->raw_name(),
                         unpack_quantized_word(stmt->src, physical_type, phys_uval));
  }

  void emit_bit_pointer_store(GlobalStoreStmt *stmt) {
    TI_ERROR_IF(
        !is_extension_supported(Arch::vulkan, Extension::quant),
        "quant store on Vulkan SPIR-V backend requires the experimental "
        "gate (ti.init(vulkan_quant_experimental=True) or env var "
        "TI_VULKAN_QUANT=1).");
    auto *get_ch = find_bit_ptr_get_ch(stmt->dest);
    DataType physical_type;
    if (get_ch->input_snode->type == SNodeType::quant_array) {
      physical_type =
          get_ch->input_snode->dt->as<QuantArrayType>()->get_physical_type();
    } else if (get_ch->input_snode->type == SNodeType::bit_struct) {
      physical_type =
          get_ch->input_snode->dt->as<BitStructType>()->get_physical_type();
    } else {
      TI_NOT_IMPLEMENTED;
    }
    SType phys_uint_stype =
        ir_->get_primitive_type(ir_->get_taichi_uint_type(physical_type));

    auto *pt = stmt->dest->ret_type->as<PointerType>();
    Type *pointee = pt->get_pointee_type();
    QuantIntType *qit = nullptr;
    QuantFixedType *qfxt = nullptr;
    int num_bits = 0;
    bool is_signed = false;
    if ((qit = pointee->cast<QuantIntType>())) {
      num_bits = qit->get_num_bits();
      is_signed = qit->get_is_signed();
    } else if ((qfxt = pointee->cast<QuantFixedType>())) {
      auto *digits_qit = qfxt->get_digits_type()->as<QuantIntType>();
      num_bits = digits_qit->get_num_bits();
      is_signed = digits_qit->get_is_signed();
    } else {
      TI_NOT_IMPLEMENTED;
    }

    // Convert the input value to a `num_bits`-wide digits integer in the
    // physical-uint type.
    spirv::Value src_val = ir_->query_value(stmt->val->raw_name());
    spirv::Value digits_uval;
    if (qfxt != nullptr) {
      // digits = round(src / scale)  (LLVM uses fp-to-int with rounding-
      // to-nearest-even via `FPToSI/UI`; SPIR-V does the same).
      DataType compute_type = qfxt->get_compute_type();
      SType compute_stype = ir_->get_primitive_type(compute_type);
      spirv::Value scale_v;
      if (compute_type->is_primitive(PrimitiveTypeID::f64)) {
        scale_v = ir_->float_immediate_number(
            compute_stype, 1.0 / qfxt->get_scale());
      } else {
        scale_v = ir_->float_immediate_number(
            compute_stype, static_cast<float>(1.0 / qfxt->get_scale()));
      }
      // src / scale  ==  src * (1/scale).  Use FMul for precision.
      spirv::Value scaled =
          ir_->make_value(spv::OpFMul, compute_stype, src_val, scale_v);
      // Round to nearest via GLSL std450 RoundEven (== inst id 2).  This
      // matches LLVM's FPToSI behavior under default IEEE rounding (RNE)
      // for all values that fit in num_bits.
      // GLSLstd450RoundEven == 2.
      spirv::Value rounded =
          ir_->call_glsl450(compute_stype, /*GLSLstd450RoundEven=*/2, scaled);
      // FPToSI / FPToUI to the physical-width integer.  Use SIGNED
      // conversion when the quant int is signed (negative floats with
      // OpConvertFToU are undefined in SPIR-V and on most drivers
      // produce 0, which would silently zero out every negative cell).
      // We then bitcast through the physical-width signed integer type
      // before reaching `phys_uint_stype`; ir_->cast handles
      // signed<->unsigned same-width as a clean OpBitcast.
      if (is_signed) {
        DataType phys_signed_dt;
        switch (data_type_bits(physical_type)) {
          case 16:
            phys_signed_dt = PrimitiveType::i16;
            break;
          case 32:
            phys_signed_dt = PrimitiveType::i32;
            break;
          case 64:
            phys_signed_dt = PrimitiveType::i64;
            break;
          default:
            TI_NOT_IMPLEMENTED;
        }
        SType phys_signed_stype = ir_->get_primitive_type(phys_signed_dt);
        spirv::Value digits_signed =
            ir_->make_value(spv::OpConvertFToS, phys_signed_stype, rounded);
        digits_uval = ir_->cast(phys_uint_stype, digits_signed);
      } else {
        digits_uval = ir_->cast(phys_uint_stype, rounded);
      }
    } else {
      // QuantInt: just cast the input integer to physical uint width.
      digits_uval = ir_->cast(phys_uint_stype, src_val);
    }

    // Build the mask: ((1u << num_bits) - 1u) << bit_off
    spirv::Value bit_off_u32 = query_bit_offset(stmt->dest);
    if (bit_off_u32.stype.id != phys_uint_stype.id) {
      bit_off_u32 = ir_->cast(phys_uint_stype, bit_off_u32);
    }
    spirv::Value field_mask;
    if (num_bits == static_cast<int>(ir_->get_primitive_type_size(physical_type) * 8)) {
      // Full word: mask = ~0
      field_mask = ir_->make_value(
          spv::OpNot, phys_uint_stype,
          ir_->uint_immediate_number(phys_uint_stype, 0u));
    } else {
      uint64_t one = 1ull;
      uint64_t mask_lo = (one << static_cast<uint64_t>(num_bits)) - one;
      field_mask =
          ir_->uint_immediate_number(phys_uint_stype, mask_lo);
    }
    // Truncate digits to num_bits and shift into place.
    spirv::Value digits_truncated =
        ir_->make_value(spv::OpBitwiseAnd, phys_uint_stype, digits_uval,
                        field_mask);
    spirv::Value digits_shifted =
        ir_->make_value(spv::OpShiftLeftLogical, phys_uint_stype,
                        digits_truncated, bit_off_u32);
    spirv::Value mask_shifted =
        ir_->make_value(spv::OpShiftLeftLogical, phys_uint_stype, field_mask,
                        bit_off_u32);
    spirv::Value mask_inv =
        ir_->make_value(spv::OpNot, phys_uint_stype, mask_shifted);
    (void)is_signed;  // truncation handles sign for both branches.

    // Distinct logical cells can share one physical word. Match LLVM's
    // atomic_set_partial_bits path so parallel stores preserve their neighbors.
    DataType phys_uint_dt = ir_->get_taichi_uint_type(physical_type);
    auto buf_ptr = at_buffer(stmt->dest, phys_uint_dt);
    ir_->atomic_operation(
        buf_ptr, digits_shifted,
        [&](spirv::Value old_word, spirv::Value replacement) {
          auto cleared = ir_->make_value(spv::OpBitwiseAnd, phys_uint_stype,
                                         old_word, mask_inv);
          return ir_->make_value(spv::OpBitwiseOr, phys_uint_stype, cleared,
                                 replacement);
        },
        phys_uint_dt);
  }

  // -----------------------------------------------------------------
  // G9.4 (2026-05-02): atomic_add on a bit-pointer (quant_array /
  // bit_struct member).  Mirrors the LLVM runtime helper
  //   atomic_add_partial_bits_b##N(ptr, off, bits, val):
  //     do {
  //       old = *ptr;
  //       new = (old & ~mask) | ((old + (val << off)) & mask);
  //     } while (!atomicCAS(ptr, old, new));
  // Mask the sum to the target field and preserve all neighboring bits.
  // Decode the successful CAS's old word using the ordinary load rules.
  //
  // Limitations:
  //   * Only AtomicOpType::add is supported (matches the LLVM
  //     `quant_type_atomic` early-return in codegen_llvm.cpp:1402).
  //   * Physical word must be 32 or 64 bits; 64-bit atomics need the
  //     corresponding device capability.
  //   * QuantFloat (shared exponent) is rejected at the field-type
  //     dispatch below; G9.3c will lift that restriction.
  // -----------------------------------------------------------------
  void emit_bit_pointer_atomic_add(AtomicOpStmt *stmt) {
    TI_ERROR_IF(
        !is_extension_supported(Arch::vulkan, Extension::quant),
        "atomic_add on a quant bit pointer requires the experimental gate "
        "(ti.init(vulkan_quant_experimental=True) or env var "
        "TI_VULKAN_QUANT=1).");
    TI_ERROR_IF(stmt->op_type != AtomicOpType::add,
                "Only atomic_add is supported on quant bit pointers on the "
                "Vulkan SPIR-V backend (got op={}).",
                atomic_op_type_name(stmt->op_type));
    auto *get_ch = find_bit_ptr_get_ch(stmt->dest);
    DataType physical_type;
    if (get_ch->input_snode->type == SNodeType::quant_array) {
      physical_type =
          get_ch->input_snode->dt->as<QuantArrayType>()->get_physical_type();
    } else if (get_ch->input_snode->type == SNodeType::bit_struct) {
      physical_type =
          get_ch->input_snode->dt->as<BitStructType>()->get_physical_type();
    } else {
      TI_NOT_IMPLEMENTED;
    }
    const int phys_bits = data_type_bits(physical_type);
    TI_ERROR_IF(phys_bits != 32 && phys_bits != 64,
                "atomic_add on quant bit pointer requires a 32-bit or 64-bit "
                "physical word (got {} bits).",
                phys_bits);
    SType phys_uint_stype =
        ir_->get_primitive_type(ir_->get_taichi_uint_type(physical_type));

    auto *pt = stmt->dest->ret_type->as<PointerType>();
    Type *pointee = pt->get_pointee_type();
    QuantIntType *qit = nullptr;
    QuantFixedType *qfxt = nullptr;
    int num_bits = 0;
    bool is_signed = false;
    if ((qit = pointee->cast<QuantIntType>())) {
      num_bits = qit->get_num_bits();
      is_signed = qit->get_is_signed();
    } else if ((qfxt = pointee->cast<QuantFixedType>())) {
      auto *digits_qit = qfxt->get_digits_type()->as<QuantIntType>();
      num_bits = digits_qit->get_num_bits();
      is_signed = digits_qit->get_is_signed();
    } else {
      TI_NOT_IMPLEMENTED;  // G9.3c: shared-exponent QuantFloat
    }

    // Convert the user-supplied delta to a `num_bits`-wide digits integer
    // in physical-uint form (same scaling pipeline as emit_bit_pointer_store).
    spirv::Value src_val = ir_->query_value(stmt->val->raw_name());
    spirv::Value digits_uval;
    if (qfxt != nullptr) {
      DataType compute_type = qfxt->get_compute_type();
      SType compute_stype = ir_->get_primitive_type(compute_type);
      spirv::Value scale_v;
      if (compute_type->is_primitive(PrimitiveTypeID::f64)) {
        scale_v = ir_->float_immediate_number(compute_stype,
                                              1.0 / qfxt->get_scale());
      } else {
        scale_v = ir_->float_immediate_number(
            compute_stype, static_cast<float>(1.0 / qfxt->get_scale()));
      }
      spirv::Value scaled =
          ir_->make_value(spv::OpFMul, compute_stype, src_val, scale_v);
      spirv::Value rounded =
          ir_->call_glsl450(compute_stype, /*GLSLstd450RoundEven=*/2, scaled);
      if (is_signed) {
        DataType phys_signed_dt;
        switch (phys_bits) {
          case 32: phys_signed_dt = PrimitiveType::i32; break;
          case 64: phys_signed_dt = PrimitiveType::i64; break;
          default: TI_NOT_IMPLEMENTED;
        }
        SType phys_signed_stype = ir_->get_primitive_type(phys_signed_dt);
        spirv::Value digits_signed =
            ir_->make_value(spv::OpConvertFToS, phys_signed_stype, rounded);
        digits_uval = ir_->cast(phys_uint_stype, digits_signed);
      } else {
        digits_uval = ir_->cast(phys_uint_stype, rounded);
      }
    } else {
      digits_uval = ir_->cast(phys_uint_stype, src_val);
    }

    // Build masks/shifts (truncate digits to num_bits, shift to bit_off).
    spirv::Value bit_off_u32 = query_bit_offset(stmt->dest);
    if (bit_off_u32.stype.id != phys_uint_stype.id) {
      bit_off_u32 = ir_->cast(phys_uint_stype, bit_off_u32);
    }
    spirv::Value field_mask;
    if (num_bits == phys_bits) {
      field_mask = ir_->make_value(
          spv::OpNot, phys_uint_stype,
          ir_->uint_immediate_number(phys_uint_stype, 0u));
    } else {
      uint64_t mask_lo = (uint64_t(1) << static_cast<uint64_t>(num_bits)) - 1;
      field_mask = ir_->uint_immediate_number(phys_uint_stype, mask_lo);
    }
    spirv::Value digits_truncated = ir_->make_value(
        spv::OpBitwiseAnd, phys_uint_stype, digits_uval, field_mask);
    spirv::Value digits_shifted =
        ir_->make_value(spv::OpShiftLeftLogical, phys_uint_stype,
                        digits_truncated, bit_off_u32);
    spirv::Value mask_shifted = ir_->make_value(
        spv::OpShiftLeftLogical, phys_uint_stype, field_mask, bit_off_u32);
    spirv::Value mask_inv =
        ir_->make_value(spv::OpNot, phys_uint_stype, mask_shifted);
    (void)is_signed;

    auto physical_uint = ir_->get_taichi_uint_type(physical_type);
    auto buffer_pointer = at_buffer(stmt->dest, physical_uint);
    auto old_word = ir_->atomic_operation(
        buffer_pointer, digits_shifted,
        [&](spirv::Value previous, spirv::Value delta) {
          auto sum =
              ir_->make_value(spv::OpIAdd, phys_uint_stype, previous, delta);
          auto field = ir_->make_value(spv::OpBitwiseAnd, phys_uint_stype, sum,
                                       mask_shifted);
          auto neighbors = ir_->make_value(spv::OpBitwiseAnd, phys_uint_stype,
                                           previous, mask_inv);
          return ir_->make_value(spv::OpBitwiseOr, phys_uint_stype, neighbors,
                                 field);
        },
        physical_uint);
    ir_->register_value(
        stmt->raw_name(),
        unpack_quantized_word(stmt->dest, physical_type, old_word));
  }

  // -----------------------------------------------------------------
  // G9.3b (2026-05-01): BitStructStoreStmt visitor.
  //
  // BitStructStoreStmt is produced by transforms/optimize_bit_struct_stores
  // .cpp from grouped GlobalStoreStmt's whose dest is a GetChStmt(bit_struct).
  // It carries (ptr, ch_ids, values, is_atomic) where `ptr` is the pointer
  // to the bit_struct's physical word and `ch_ids[i]` indexes into
  // BitStructType.  This visitor packs all (ch_id, value) pairs into one
  // RMW on the physical word.
  //
  // Limitations (intentional, in this iteration):
  //   * QuantFloat with shared exponent: TI_NOT_IMPLEMENTED (G9.3c).
  //   * is_atomic == true after the IR pass means atomic-demotion did
  //     NOT cover all members (e.g., user only wrote 1 of 3 fields).
  //     Vulkan SPIR-V atomic CAS-loop is G9.4 -- we still execute a
  //     non-atomic RMW here so single-threaded correctness holds, but
  //     concurrent writers to the SAME word produce UB.  This matches
  //     the existing G9.3a quant_array store contract.
  // -----------------------------------------------------------------
  void visit(BitStructStoreStmt *stmt) override {
    TI_ERROR_IF(
        !is_extension_supported(Arch::vulkan, Extension::quant),
        "BitStructStoreStmt on Vulkan SPIR-V backend requires the "
        "experimental gate (ti.init(vulkan_quant_experimental=True) or "
        "env var TI_VULKAN_QUANT=1).");
    auto *bst = stmt->get_bit_struct();
    DataType physical_type = bst->get_physical_type();
    SType phys_uint_stype =
        ir_->get_primitive_type(ir_->get_taichi_uint_type(physical_type));
    const int phys_bits = data_type_bits(physical_type);

    // Reject shared-exponent QuantFloat layouts (any member that owns a
    // shared exponent or has an exponent_users list).  The MPM/baseline
    // BitpackedFields used by g9_quant_baseline.py never trips this.
    for (int i = 0; i < bst->get_num_members(); i++) {
      auto *mtype = bst->get_member_type(i);
      if (mtype->is<QuantFloatType>()) {
        TI_NOT_IMPLEMENTED  // G9.3c: shared-exponent quant_float on Vulkan
      }
    }

    spirv::Value packed =
        ir_->uint_immediate_number(phys_uint_stype, uint64_t(0));
    spirv::Value total_mask =
        ir_->uint_immediate_number(phys_uint_stype, uint64_t(0));

    for (int i = 0; i < (int)stmt->ch_ids.size(); i++) {
      const int ch_id = stmt->ch_ids[i];
      Stmt *val_stmt = stmt->values[i];
      Type *member_type = bst->get_member_type(ch_id);
      const int bit_off = bst->get_member_bit_offset(ch_id);

      QuantIntType *qit = nullptr;
      QuantFixedType *qfxt = nullptr;
      int num_bits = 0;
      bool is_signed = false;
      if ((qit = member_type->cast<QuantIntType>())) {
        num_bits = qit->get_num_bits();
        is_signed = qit->get_is_signed();
      } else if ((qfxt = member_type->cast<QuantFixedType>())) {
        auto *digits_qit = qfxt->get_digits_type()->as<QuantIntType>();
        num_bits = digits_qit->get_num_bits();
        is_signed = digits_qit->get_is_signed();
      } else {
        TI_NOT_IMPLEMENTED;
      }

      spirv::Value src_val = ir_->query_value(val_stmt->raw_name());
      spirv::Value digits_uval;
      if (qfxt != nullptr) {
        DataType compute_type = qfxt->get_compute_type();
        SType compute_stype = ir_->get_primitive_type(compute_type);
        spirv::Value scale_v;
        if (compute_type->is_primitive(PrimitiveTypeID::f64)) {
          scale_v = ir_->float_immediate_number(
              compute_stype, 1.0 / qfxt->get_scale());
        } else {
          scale_v = ir_->float_immediate_number(
              compute_stype, static_cast<float>(1.0 / qfxt->get_scale()));
        }
        spirv::Value scaled =
            ir_->make_value(spv::OpFMul, compute_stype, src_val, scale_v);
        spirv::Value rounded =
            ir_->call_glsl450(compute_stype, /*GLSLstd450RoundEven=*/2, scaled);
        if (is_signed) {
          DataType phys_signed_dt;
          switch (phys_bits) {
            case 16: phys_signed_dt = PrimitiveType::i16; break;
            case 32: phys_signed_dt = PrimitiveType::i32; break;
            case 64: phys_signed_dt = PrimitiveType::i64; break;
            default: TI_NOT_IMPLEMENTED;
          }
          SType phys_signed_stype = ir_->get_primitive_type(phys_signed_dt);
          spirv::Value digits_signed =
              ir_->make_value(spv::OpConvertFToS, phys_signed_stype, rounded);
          digits_uval = ir_->cast(phys_uint_stype, digits_signed);
        } else {
          digits_uval = ir_->cast(phys_uint_stype, rounded);
        }
      } else {
        digits_uval = ir_->cast(phys_uint_stype, src_val);
      }

      spirv::Value field_mask;
      if (num_bits == phys_bits) {
        field_mask = ir_->make_value(
            spv::OpNot, phys_uint_stype,
            ir_->uint_immediate_number(phys_uint_stype, 0u));
      } else {
        uint64_t mask_lo = (uint64_t(1) << static_cast<uint64_t>(num_bits)) - 1;
        field_mask = ir_->uint_immediate_number(phys_uint_stype, mask_lo);
      }
      spirv::Value bit_off_v = ir_->uint_immediate_number(
          phys_uint_stype, static_cast<uint64_t>(bit_off));

      spirv::Value digits_truncated = ir_->make_value(
          spv::OpBitwiseAnd, phys_uint_stype, digits_uval, field_mask);
      spirv::Value digits_shifted =
          ir_->make_value(spv::OpShiftLeftLogical, phys_uint_stype,
                          digits_truncated, bit_off_v);
      spirv::Value mask_shifted = ir_->make_value(
          spv::OpShiftLeftLogical, phys_uint_stype, field_mask, bit_off_v);

      packed = ir_->make_value(spv::OpBitwiseOr, phys_uint_stype, packed,
                               digits_shifted);
      total_mask = ir_->make_value(spv::OpBitwiseOr, phys_uint_stype,
                                   total_mask, mask_shifted);
    }

    DataType phys_uint_dt = ir_->get_taichi_uint_type(physical_type);
    // Both the CAS loop and the demoted store read and write the physical
    // word. Record the effect for dispatch barriers as well as Coherent,
    // even when no ordinary store in this task references the same root.
    mark_buffer_access(ptr_to_buffers_.at(stmt->ptr),
                       BufferBind::kAccessReadWrite);
    auto buf_ptr = at_buffer(stmt->ptr, phys_uint_dt);

    // If total_mask covers the full physical word OR every non-exponent
    // member is being written (which is what optimize_bit_struct_stores
    // demotes to non-atomic when quant_opt_atomic_demotion is on), we
    // could emit a plain store.  We always emit RMW here; for the
    // all-fields case this is at most one extra load+and+or per word.
    spirv::Value mask_inv =
        ir_->make_value(spv::OpNot, phys_uint_stype, total_mask);
    if (!stmt->is_atomic) {
      // Non-atomic RMW (single thread per word).
      spirv::Value old_word = ir_->load_variable(buf_ptr, phys_uint_stype);
      spirv::Value cleared = ir_->make_value(
          spv::OpBitwiseAnd, phys_uint_stype, old_word, mask_inv);
      spirv::Value new_word = ir_->make_value(
          spv::OpBitwiseOr, phys_uint_stype, cleared, packed);
      ir_->store_variable(buf_ptr, new_word);
    } else {
      // G9.4: atomic RMW via CAS-loop.  Reached when
      // optimize_bit_struct_stores left is_atomic=true (e.g.,
      // quant_opt_atomic_demotion=false, or stores not uniquely accessed).
      // Mirrors the LLVM atomic_set_mask path in runtime.cpp.
      const int phys_bits_local = data_type_bits(physical_type);
      TI_ERROR_IF(phys_bits_local != 32 && phys_bits_local != 64,
                  "Atomic BitStructStoreStmt requires 32-bit or 64-bit "
                  "physical word on Vulkan (got {} bits).",
                  phys_bits_local);
      ir_->atomic_operation(
          buf_ptr, packed,
          [&](spirv::Value previous, spirv::Value replacement) {
            auto neighbors = ir_->make_value(spv::OpBitwiseAnd, phys_uint_stype,
                                             previous, mask_inv);
            return ir_->make_value(spv::OpBitwiseOr, phys_uint_stype, neighbors,
                                   replacement);
          },
          phys_uint_dt);
    }
  }

  spirv::Value at_buffer(const Stmt *ptr,
                         DataType dt,
                         spirv::Value ptr_val,
                         const SNode *place = nullptr,
                         bool capture_read = false) {
    if (ptr_val.stype.dt == PrimitiveType::u64) {
      spirv::Value paddr_ptr = ir_->make_value(
          spv::OpConvertUToPtr,
          ir_->get_pointer_type(ir_->get_primitive_type(dt),
                                spv::StorageClassPhysicalStorageBuffer),
          ptr_val);
      paddr_ptr.flag = ValueKind::kPhysicalPtr;
      return paddr_ptr;
    }

    TI_ERROR_IF(
        !is_integral(ptr_val.stype.dt),
        "at_buffer failed, `ptr_val.stype.dt` is not integeral. Stmt = {} : {}",
        ptr->name(), ptr->type_hint());

    spirv::Value buffer = get_buffer_value(ptr_to_buffers_.at(ptr), dt);
    size_t width = ir_->get_primitive_type_size(dt);
    spirv::Value idx_val = ir_->make_value(
        spv::OpShiftRightLogical, ptr_val.stype, ptr_val,
        ir_->uint_immediate_number(ptr_val.stype, size_t(std::log2(width))));
    // C-2.5 (2026-05): chunked NodeAllocatorPool dispatch. ptr_to_chunk_idx_
    // carries the runtime chunk_idx propagated from pointer_lookup_or_activate
    // through the GetCh / SNodeLookup forwarding chain. Empty for
    // non-chunked pools (byte-equivalent path).
    auto chunk_it = ptr_to_chunk_idx_.find(ptr);
    if (chunk_it != ptr_to_chunk_idx_.end()) {
      TI_ASSERT(buffer.flag == spirv::ValueKind::kChunkedArrayPtr);
      return ir_->struct_array_access_chunked(
          ir_->get_primitive_type(dt), buffer, chunk_it->second, idx_val);
    }
    spirv::Instr *chain = nullptr;
    if (place && arch_ == Arch::vulkan) {
      auto &uses = dense_uses_[buffer.id];
      uses.push_back({place, {}});
      // The builder seals its instruction segment at the next function.
      // Retain patchable chains only for single-function ordinary loads.
      if (capture_read && !current_function_ && function_units_.empty() &&
          dt == ir_->get_taichi_uint_type(place->dt))
        chain = &uses.back().chain;
    }
    return ir_->struct_array_access(ir_->get_primitive_type(dt), buffer, idx_val,
                                    chain);
  }

  spirv::Value at_buffer(const Stmt *ptr, DataType dt) {
    return at_buffer(ptr, dt, ir_->query_value(ptr->raw_name()));
  }

  spirv::Value load_buffer(const Stmt *ptr, DataType dt, spirv::Value ptr_val) {
    mark_pointer_access(ptr, BufferBind::kAccessRead);
    DataType ti_buffer_type = ir_->get_taichi_uint_type(dt);

    if (ptr_val.stype.dt == PrimitiveType::u64) {
      ti_buffer_type = dt;
    } else if (dt->is_primitive(PrimitiveTypeID::u1)) {
      ti_buffer_type = PrimitiveType::i32;
    }

    auto buf_ptr = at_buffer(ptr, ti_buffer_type, ptr_val);
    auto val_bits =
        ir_->load_variable(buf_ptr, ir_->get_primitive_type(ti_buffer_type));
    if (dt->is_primitive(PrimitiveTypeID::u1))
      return ir_->cast(ir_->bool_type(), val_bits);
    return ti_buffer_type == dt
               ? val_bits
               : ir_->make_value(spv::OpBitcast, ir_->get_primitive_type(dt),
                                 val_bits);
  }

  spirv::Value load_buffer(const Stmt *ptr, DataType dt) {
    const auto *place = mark_pointer_access(ptr, BufferBind::kAccessRead,
                                            /*scalar_access=*/true);
    spirv::Value ptr_val = ir_->query_value(ptr->raw_name());

    DataType ti_buffer_type = ir_->get_taichi_uint_type(dt);

    if (ptr_val.stype.dt == PrimitiveType::u64) {
      ti_buffer_type = dt;
    } else if (dt->is_primitive(PrimitiveTypeID::u1)) {
      ti_buffer_type = PrimitiveType::i32;
    }

    auto buf_ptr = at_buffer(ptr, ti_buffer_type, ptr_val, place,
                              /*capture_read=*/true);
    auto val_bits =
        ir_->load_variable(buf_ptr, ir_->get_primitive_type(ti_buffer_type));
    if (dt->is_primitive(PrimitiveTypeID::u1))
      return ir_->cast(ir_->bool_type(), val_bits);
    return ti_buffer_type == dt
               ? val_bits
               : ir_->make_value(spv::OpBitcast, ir_->get_primitive_type(dt),
                                 val_bits);
  }

  void store_buffer(const Stmt *ptr, spirv::Value val) {
    const auto *place = mark_pointer_access(ptr, BufferBind::kAccessWrite,
                                            /*scalar_access=*/true);
    spirv::Value ptr_val = ir_->query_value(ptr->raw_name());

    DataType ti_buffer_type = ir_->get_taichi_uint_type(val.stype.dt);

    if (ptr_val.stype.dt == PrimitiveType::u64) {
      ti_buffer_type = val.stype.dt;
    } else if (val.stype.dt->is_primitive(PrimitiveTypeID::u1)) {
      ti_buffer_type = PrimitiveType::i32;
      val = ir_->make_value(spv::OpSelect, ir_->i32_type(), val,
                            ir_->const_i32_one_, ir_->const_i32_zero_);
    }

    auto buf_ptr = at_buffer(ptr, ti_buffer_type, ptr_val, place);
    auto val_bits =
        val.stype.dt == ti_buffer_type
            ? val
            : ir_->make_value(spv::OpBitcast,
                              ir_->get_primitive_type(ti_buffer_type), val);
    ir_->store_variable(buf_ptr, val_bits);
  }

  spirv::Value get_buffer_value(BufferInfo buffer, DataType dt) {
    if ((dt->is_primitive(PrimitiveTypeID::i8) ||
         dt->is_primitive(PrimitiveTypeID::u8)) &&
        !caps_->get(DeviceCapability::spirv_has_int8_storage)) {
      TI_ERROR("8-bit scalar storage is not supported by this SPIR-V device.");
    }
    if ((dt->is_primitive(PrimitiveTypeID::i16) ||
         dt->is_primitive(PrimitiveTypeID::u16)) &&
        !caps_->get(DeviceCapability::spirv_has_int16_storage)) {
      TI_ERROR("16-bit scalar storage is not supported by this SPIR-V device.");
    }
    auto type = ir_->get_primitive_type(dt);
    auto key = std::make_pair(buffer, type.id);

    const auto it = buffer_value_map_.find(key);
    if (it != buffer_value_map_.end()) {
      return it->second;
    }

    if (buffer.type == BufferType::Args) {
      compile_args_struct();

      buffer_binding_map_[key] = 0;
      buffer_value_map_[key] = args_buffer_value_;
      return args_buffer_value_;
    }

    if (buffer.type == BufferType::Rets) {
      compile_ret_struct();

      buffer_binding_map_[key] = 1;
      buffer_value_map_[key] = ret_buffer_value_;
      return ret_buffer_value_;
    }

    if (buffer.type == BufferType::ArgPack) {
      // ArgPacks have independent uniform-buffer types and bindings. Declaring
      // the ordinary Args buffer here creates an unused descriptor for kernels
      // that access only ArgPacks; generate it only on an actual Args access.
      int binding = binding_head_++;
      buffer_binding_map_[key] = binding;

      auto buffer_value = compile_argpack_struct(buffer.root_id, binding,
                                                 buffer_instance_name(buffer));
      buffer_value_map_[key] = buffer_value;
      return buffer_value;
    }

    // Binding head starts at 2, so we don't break args and rets
    int binding = binding_head_++;
    buffer_binding_map_[key] = binding;

    // C-2.5 (2026-05): chunked NodeAllocatorPool emits a descriptor array
    // of N storage buffers at this single binding. Each chunk's SSBO type
    // is the same `struct { runtime_array u32 data; }`; chunk[0] holds
    // meta + pool_data zone (Vulkan-side bound to the existing pool
    // DeviceAllocation), chunk[k>0] holds cell-only data. SPIR-V access:
    // OpAccessChain on the chunked array picks chunk[k] then indexes into
    // its u32 runtime array.
    spirv::Value buffer_value;
    if (buffer.type == BufferType::NodeAllocatorPool) {
      if (auto *contract = lookup_chunked_pool_contract(buffer.root_id[0])) {
        buffer_value = ir_->buffer_array_argument(
            type, 0, binding, contract->max_chunks,
            buffer_instance_name(buffer));
        buffer_value_map_[key] = buffer_value;
        TI_TRACE(
            "buffer name = {} (chunked, max_chunks={}), value = {}",
            buffer_instance_name(buffer), contract->max_chunks,
            buffer_value.id);
        return buffer_value;
      }
    }

    buffer_value = ir_->buffer_argument(type, 0, binding,
                                        buffer_instance_name(buffer));
    buffer_value_map_[key] = buffer_value;
    TI_TRACE("buffer name = {}, value = {}", buffer_instance_name(buffer),
             buffer_value.id);

    return buffer_value;
  }

  spirv::Value make_pointer(size_t offset) {
    if (use_64bit_pointers) {
      // This is hacky, should check out how to encode uint64 values in spirv
      return ir_->uint_immediate_number(ir_->u64_type(), offset);
    } else {
      return ir_->uint_immediate_number(ir_->u32_type(), uint32_t(offset));
    }
  }

  void compile_args_struct() {
    if (!ctx_attribs_->has_args())
      return;

    // Generate struct IR
    tinyir::Block blk;
    std::unordered_map<std::vector<int>, const tinyir::Type *,
                       hashing::Hasher<std::vector<int>>>
        element_types;
    std::unordered_map<std::vector<int>, const taichi::lang::Type *,
                       hashing::Hasher<std::vector<int>>>
        element_taichi_types;
    std::vector<const tinyir::Type *> root_element_types;
    bool has_buffer_ptr =
        caps_->get(DeviceCapability::spirv_has_physical_storage_buffer);
    std::function<void(const std::vector<int> &indices, const Type *type)>
        add_types_to_element_types =
            [&](const std::vector<int> &indices, const Type *type) {
              auto spirv_type = translate_ti_type(blk, type, has_buffer_ptr);
              if (auto struct_type = type->cast<taichi::lang::StructType>()) {
                for (int j = 0; j < struct_type->elements().size(); ++j) {
                  std::vector<int> indices_copy = indices;
                  indices_copy.push_back(j);
                  add_types_to_element_types(indices_copy,
                                             struct_type->elements()[j].type);
                }
              }
              element_taichi_types[indices] = type;
              element_types[indices] = spirv_type;
            };
    for (int i = 0; i < ctx_attribs_->args_type()->elements().size(); i++) {
      auto *type = ctx_attribs_->args_type()->elements()[i].type;
      auto spirv_type = translate_ti_type(blk, type, has_buffer_ptr);
      element_types[{i}] = spirv_type;
      element_taichi_types[{i}] = type;
      root_element_types.push_back(spirv_type);
      if (auto struct_type = type->cast<taichi::lang::StructType>()) {
        for (int j = 0; j < struct_type->elements().size(); ++j) {
          add_types_to_element_types({i, j}, struct_type->elements()[j].type);
        }
      }
    }
    const tinyir::Type *struct_type =
        blk.emplace_back<StructType>(root_element_types);

    // Reduce struct IR
    std::unordered_map<const tinyir::Type *, const tinyir::Type *> old2new;
    auto reduced_blk = ir_reduce_types(&blk, old2new);
    struct_type = old2new[struct_type];

    for (auto &element : root_element_types) {
      element = old2new[element];
    }
    for (auto &element : element_types) {
      element.second = old2new[element.second];
    }

    // Layout & translate to SPIR-V
    STD140LayoutContext layout_ctx;
    auto ir2spirv_map =
        ir_translate_to_spirv(reduced_blk.get(), layout_ctx, ir_.get());
    args_struct_type_.id = ir2spirv_map[struct_type];

    // Must use the same type in ArgLoadStmt as in the args struct,
    // otherwise the validation will fail.
    for (auto &element : element_types) {
      spirv::SType spirv_type;
      spirv_type.id = ir2spirv_map.at(element.second);
      spirv_type.dt = element_taichi_types[element.first];
      args_struct_types_[element.first] = spirv_type;
    }

    args_buffer_value_ =
        ir_->uniform_struct_argument(args_struct_type_, 0, 0, "args");
    if (compact_aot_)
      ir_->reuse_dispatch_arguments(args_buffer_value_);
  }

  spirv::Value compile_argpack_struct(const std::vector<int> &arg_id,
                                      int binding,
                                      const std::string &buffer_name) {
    spirv::SType argpack_struct_type;
    // Generate struct IR
    tinyir::Block blk;
    std::unordered_map<std::vector<int>, const tinyir::Type *,
                       hashing::Hasher<std::vector<int>>>
        element_types;
    std::unordered_map<std::vector<int>, const taichi::lang::Type *,
                       hashing::Hasher<std::vector<int>>>
        element_taichi_types;
    std::vector<const tinyir::Type *> root_element_types;
    bool has_buffer_ptr =
        caps_->get(DeviceCapability::spirv_has_physical_storage_buffer);
    std::function<void(const std::vector<int> &indices, const Type *type)>
        add_types_to_element_types =
            [&](const std::vector<int> &indices, const Type *type) {
              auto spirv_type = translate_ti_type(blk, type, has_buffer_ptr);
              if (auto struct_type = type->cast<taichi::lang::StructType>()) {
                for (int j = 0; j < struct_type->elements().size(); ++j) {
                  std::vector<int> indices_copy = indices;
                  indices_copy.push_back(j);
                  add_types_to_element_types(indices_copy,
                                             struct_type->elements()[j].type);
                }
              }
              element_taichi_types[indices] = type;
              element_types[indices] = spirv_type;
            };
    const lang::StructType *argpack_type =
        ctx_attribs_->argpack_type(arg_id)->as<lang::StructType>();
    for (int i = 0; i < argpack_type->elements().size(); i++) {
      auto *type = argpack_type->elements()[i].type;
      auto spirv_type = translate_ti_type(blk, type, has_buffer_ptr);
      element_types[{i}] = spirv_type;
      element_taichi_types[{i}] = type;
      root_element_types.push_back(spirv_type);
      if (auto struct_type = type->cast<taichi::lang::StructType>()) {
        for (int j = 0; j < struct_type->elements().size(); ++j) {
          add_types_to_element_types({i, j}, struct_type->elements()[j].type);
        }
      }
    }
    const tinyir::Type *struct_type =
        blk.emplace_back<StructType>(root_element_types);

    // Reduce struct IR
    std::unordered_map<const tinyir::Type *, const tinyir::Type *> old2new;
    auto reduced_blk = ir_reduce_types(&blk, old2new);
    struct_type = old2new[struct_type];

    for (auto &element : root_element_types) {
      element = old2new[element];
    }
    for (auto &element : element_types) {
      element.second = old2new[element.second];
    }

    // Layout & translate to SPIR-V
    STD140LayoutContext layout_ctx;
    auto ir2spirv_map =
        ir_translate_to_spirv(reduced_blk.get(), layout_ctx, ir_.get());
    argpack_struct_type.id = ir2spirv_map[struct_type];
    argpack_struct_type.dt = argpack_type;

    // Must use the same type in ArgLoadStmt as in the args struct,
    // otherwise the validation will fail.
    for (auto &element : element_types) {
      spirv::SType spirv_type;
      spirv_type.id = ir2spirv_map.at(element.second);
      spirv_type.dt = element_taichi_types[element.first];
      argpack_struct_types_[arg_id][element.first] = spirv_type;
    }

    argpack_types_[arg_id] = argpack_struct_type;
    argpack_buffer_values_[arg_id] = ir_->uniform_struct_argument(
        argpack_struct_type, 0, binding, buffer_name);
    return argpack_buffer_values_[arg_id];
  }

  void compile_ret_struct() {
    if (!ctx_attribs_->has_rets())
      return;

    // Generate struct IR
    tinyir::Block blk;
    std::vector<const tinyir::Type *> element_types;
    bool has_buffer_ptr =
        caps_->get(DeviceCapability::spirv_has_physical_storage_buffer);
    for (auto &element : ctx_attribs_->rets_type()->elements()) {
      element_types.push_back(
          translate_ti_type(blk, element.type, has_buffer_ptr));
    }
    const tinyir::Type *struct_type =
        blk.emplace_back<StructType>(element_types);

    // Reduce struct IR
    std::unordered_map<const tinyir::Type *, const tinyir::Type *> old2new;
    auto reduced_blk = ir_reduce_types(&blk, old2new);
    struct_type = old2new[struct_type];

    for (auto &element : element_types) {
      element = old2new[element];
    }

    // Layout & translate to SPIR-V
    STD430LayoutContext layout_ctx;
    auto ir2spirv_map =
        ir_translate_to_spirv(reduced_blk.get(), layout_ctx, ir_.get());
    ret_struct_type_.id = ir2spirv_map[struct_type];

    rets_struct_types_.resize(element_types.size());
    for (int i = 0; i < element_types.size(); i++) {
      rets_struct_types_[i].id = ir2spirv_map.at(element_types[i]);
      if (i < ctx_attribs_->rets_type()->elements().size()) {
        rets_struct_types_[i].dt =
            ctx_attribs_->rets_type()->get_element_type({i});
      } else {
        rets_struct_types_[i].dt = PrimitiveType::i32;
      }
    }

    ret_buffer_value_ =
        ir_->buffer_struct_argument(ret_struct_type_, 0, 1, "rets");
  }

  std::vector<BufferBind> get_buffer_binds() {
    std::vector<BufferBind> result;
    auto has_descriptor_binding = [&](const BufferInfo &buffer) {
      return std::any_of(buffer_binding_map_.begin(), buffer_binding_map_.end(),
                         [&](const auto &binding) {
                           return binding.first.first == buffer;
                         });
    };
    for (auto &[key, val] : buffer_binding_map_) {
      BufferBind bb{key.first, int(val)};
      if (auto access = buffer_access_map_.find(key.first);
          access != buffer_access_map_.end()) {
        bb.access = access->second;
      }
      // C-2.5 (2026-05): mark chunked NodeAllocatorPool bindings so the
      // runtime emits rw_buffer_array(N) instead of rw_buffer(1). The
      // allocator's chunks() vector is the source of truth at dispatch
      // time; chunk_count is just a positive marker matching contract.
      if (key.first.type == BufferType::NodeAllocatorPool) {
        if (auto *contract =
                lookup_chunked_pool_contract(key.first.root_id[0])) {
          bb.chunk_count = contract->max_chunks;
        }
      }
      result.push_back(bb);
    }
    for (auto &[buffer, access] : buffer_access_map_) {
      if (buffer.type != BufferType::ExtArr || has_descriptor_binding(buffer)) {
        continue;
      }
      // Physical-storage-buffer ndarray pointers do not create ExtArr
      // descriptors. Keep an access-only bind so the runtime can barrier the
      // underlying data/grad DeviceAllocation between dispatches.
      result.push_back(BufferBind{buffer, -1, 0, access});
    }
    return result;
  }

  std::vector<TextureBind> get_texture_binds() {
    return texture_binds_;
  }

  std::vector<AccelerationStructureBind>
  get_acceleration_structure_binds() {
    return acceleration_structure_binds_;
  }

  void push_loop_control_labels(spirv::Label continue_label,
                                spirv::Label merge_label) {
    continue_label_stack_.push_back(continue_label);
    merge_label_stack_.push_back(merge_label);
  }

  void pop_loop_control_labels() {
    continue_label_stack_.pop_back();
    merge_label_stack_.pop_back();
  }

  const spirv::Label current_continue_label() const {
    return continue_label_stack_.back();
  }

  const spirv::Label current_merge_label() const {
    return merge_label_stack_.back();
  }

  const spirv::Label return_label() const {
    return continue_label_stack_.front();
  }

  Arch arch_;
  DeviceCapabilityConfig *caps_;

  struct BufferInfoTypeTupleHasher {
    std::size_t operator()(const std::pair<BufferInfo, int> &buf) const {
      return BufferInfoHasher()(buf.first) ^ (buf.second << 5);
    }
  };

  spirv::SType args_struct_type_;
  spirv::Value args_buffer_value_;
  bool compact_aot_;
  bool preserve_float_roundtrips_;
  const uint32_t vulkan_stack_limit_;
  const uint32_t compute_units_;
  const uint32_t subgroup_size_;

  std::unordered_map<std::vector<int>,
                     spirv::SType,
                     hashing::Hasher<std::vector<int>>>
      args_struct_types_;
  std::unordered_map<std::vector<int>,
                     std::unordered_map<std::vector<int>,
                                        spirv::SType,
                                        hashing::Hasher<std::vector<int>>>,
                     hashing::Hasher<std::vector<int>>>
      argpack_struct_types_;
  std::unordered_map<std::vector<int>,
                     spirv::SType,
                     hashing::Hasher<std::vector<int>>>
      argpack_types_;
  std::unordered_map<std::vector<int>,
                     spirv::Value,
                     hashing::Hasher<std::vector<int>>>
      argpack_buffer_values_;

  std::vector<spirv::SType> rets_struct_types_;

  spirv::SType ret_struct_type_;
  spirv::Value ret_buffer_value_;

  std::shared_ptr<spirv::IRBuilder> ir_;  // spirv binary code builder
  std::unordered_map<std::pair<BufferInfo, int>,
                     spirv::Value,
                     BufferInfoTypeTupleHasher>
      buffer_value_map_;
  std::unordered_map<std::pair<BufferInfo, int>,
                     uint32_t,
                     BufferInfoTypeTupleHasher>
      buffer_binding_map_;
  std::unordered_map<BufferInfo, uint32_t, BufferInfoHasher> buffer_access_map_;
  std::unordered_map<int, uint32_t> dense_place_access_;
  std::unordered_set<BufferInfo, BufferInfoHasher> coherent_roots_;
  std::unordered_set<BufferInfo, BufferInfoHasher> unknown_access_roots_;
  struct DenseUse {
    const SNode *place;
    spirv::Instr chain;
  };
  std::unordered_map<uint32_t, std::vector<DenseUse>> dense_uses_;
  std::vector<TextureBind> texture_binds_;
  std::set<std::tuple<Function *, int, std::vector<int>>> texture_paths_;
  std::set<std::vector<int>> filtered_textures_;
  std::set<std::vector<int>> comparison_textures_;
  spirv::Value model_block_x_;
  std::map<int, spirv::Value> model_shared_variables_;
  std::unordered_set<int> model_shared_cas_;
  std::unordered_set<const AllocaStmt *> shared_cas_allocations_;
  std::set<std::vector<int>> sampling_textures_;
  std::uint64_t sampled_image_descriptor_count_{0};
  std::vector<AccelerationStructureBind> acceleration_structure_binds_;
  std::unordered_map<std::vector<int>,
                     spirv::Value,
                     hashing::Hasher<std::vector<int>>>
      argid_to_acceleration_structure_value_;
  std::unordered_map<Stmt *, std::uint32_t> ray_query_result_masks_;
  std::vector<spirv::Value> shared_array_binds_;
  spirv::Value kernel_function_;
  Function *current_function_{nullptr};
  std::optional<TailLoop> tail_loop_;
  DescriptorPaths function_descriptors_;
  std::unordered_map<Function *, FunctionLayout> function_layouts_;
  FunctionUnits function_units_;
  std::vector<PendingFunction *> pending_functions_;
  std::map<std::pair<std::vector<int>, bool>, BufferInfo> function_array_buffers_;
  uint32_t stride_block_{0};
  std::map<std::tuple<std::vector<int>, int, int, uint32_t>, std::vector<Value>>
      block_strides_;
  std::vector<Value> function_arguments_;
  std::unordered_map<Stmt *, Value> local_values_;
  spirv::Label kernel_return_label_;
  bool gen_label_{false};

  int binding_head_{2};  // Args:0, Ret:1

  /*
  std::unordered_map<int, spirv::CompiledSpirvSNode>
      spirv_snodes_;  // maps root id to spirv snode
      */

  OffloadedStmt *const task_ir_;  // not owned
  bool scalar_reduction_checked_{false};
  AtomicOpStmt *scalar_reduction_{nullptr};
  IntegerReductionPlan integer_reductions_;
  spirv::Value integer_last_;
  const std::vector<CompiledSNodeStructs> &compiled_structs_;
  const std::unordered_map<int, int> &snode_to_root_;
  const ShaderBodyPlans &body_plans_;
  const KernelContextAttributes *const ctx_attribs_;  // not owned
  const std::string task_name_;
  // G11-A (2026-05): mirrored from KernelCodegen::Params; controls whether
  // SNodeOpType::deactivate on a bitmasked SNode emits an extra "if 1->0
  // flipper: memset(cell, 0)" sequence after OpAtomicAnd. Default false =
  // vanilla 1.7.4 / taichi-dev 行为（仅翻 mask 位）。
  const bool bitmasked_clear_data_on_deactivate_{false};
  const bool listgen_subgroup_ballot_{false};
  const bool listgen_reuse_{false};
  std::vector<spirv::Label> continue_label_stack_;
  std::vector<spirv::Label> merge_label_stack_;

  std::unordered_set<const Stmt *> offload_loop_motion_;

  TaskAttributes task_attribs_;
  std::unordered_map<int, GetRootStmt *>
      root_stmts_;  // maps root id to get root stmt
  std::unordered_map<const Stmt *, BufferInfo> ptr_to_buffers_;
  // G9.2 (2026-04-30): bit-pointer side table.  When a stmt's ret_type is
  // PointerType{is_bit_pointer=true} (produced by SNodeLookupStmt of a
  // quant_array, or in the future by GetChStmt of a bit_struct member),
  // its raw_name SSA value holds the *byte* address of the containing
  // physical word and the bit offset is tracked here as a parallel u32
  // SSA value.  GlobalLoadStmt / GlobalStoreStmt then emit the shift /
  // mask / sign-extend sequence using these two values.  Empty when
  // vulkan_quant_experimental is OFF (the entry is only ever populated
  // by the new quant_array branch in SNodeLookupStmt, which itself only
  // runs for fields whose extension was admitted by extension.cpp).
  std::unordered_map<const Stmt *, spirv::Value> bit_ptr_bit_offsets_;
  // C-2.5 (2026-05): chunk-index side table parallel to ptr_to_buffers_.
  // When a Stmt's byte address resolves to a NodeAllocatorPool buffer that
  // uses a chunked descriptor array (allocator_kind=Chunked, max_chunks>1),
  // the runtime chunk_idx SSA value is stashed here. at_buffer() consumes
  // it via struct_array_access_chunked. Empty for non-chunked pools and
  // for non-NodeAllocatorPool routings; the addressing path is then
  // byte-equivalent to vanilla.
  std::unordered_map<const Stmt *, spirv::Value> ptr_to_chunk_idx_;
  std::unordered_map<std::vector<int>, Value, hashing::Hasher<std::vector<int>>>
      argid_to_tex_value_;
};
}  // namespace

static void spriv_message_consumer(spv_message_level_t level,
                                   const char *source,
                                   const spv_position_t &position,
                                   const char *message) {
  // TODO: Maybe we can add a macro, e.g. TI_LOG_AT_LEVEL(lv, ...)
  if (level <= SPV_MSG_FATAL) {
    TI_ERROR("{}\n[{}:{}:{}] {}", source, position.index, position.line,
             position.column, message);
  } else if (level <= SPV_MSG_WARNING) {
    TI_WARN("{}\n[{}:{}:{}] {}", source, position.index, position.line,
            position.column, message);
  } else if (level <= SPV_MSG_INFO) {
    TI_INFO("{}\n[{}:{}:{}] {}", source, position.index, position.line,
            position.column, message);
  } else if (level <= SPV_MSG_INFO) {
    TI_TRACE("{}\n[{}:{}:{}] {}", source, position.index, position.line,
             position.column, message);
  }
}

std::vector<SpvStats> get_last_spv_stats() {
  auto &state = spv_stats_state();
  std::lock_guard<std::mutex> guard(state.stats_mutex);
  return state.last_stats;
}

void clear_last_spv_stats() {
  auto &state = spv_stats_state();
  std::lock_guard<std::mutex> guard(state.stats_mutex);
  state.last_stats.clear();
}

KernelCodegen::KernelCodegen(Params &&params)
    : params_(std::move(params)), ctx_attribs_(*params_.kernel, &params_.caps) {
  TI_ASSERT(params_.kernel);
  TI_ASSERT(params_.ir_root);
  ctx_attribs_.descriptor_array_offsets =
      params_.arch == Arch::vulkan &&
      !params_.caps.get(DeviceCapability::spirv_has_physical_storage_buffer) &&
      std::any_of(ctx_attribs_.args().begin(), ctx_attribs_.args().end(),
                  [](const auto &arg) {
                    return arg.second.ptype == ParameterType::kNdarray;
                  });

  uint32_t spirv_version = params_.caps.get(DeviceCapability::spirv_version);

  if (spirv_version >= 0x10600) {
    target_env_ = SPV_ENV_VULKAN_1_3;
  } else if (spirv_version >= 0x10500) {
    target_env_ = SPV_ENV_VULKAN_1_2;
  } else if (spirv_version >= 0x10400) {
    target_env_ = SPV_ENV_VULKAN_1_1_SPIRV_1_4;
  } else if (spirv_version >= 0x10300) {
    target_env_ = SPV_ENV_VULKAN_1_1;
  } else {
    target_env_ = SPV_ENV_VULKAN_1_0;
  }

  spirv_opt_options_.set_run_validator(false);
  // Workgroup dimensions and allocations are part of the task's binding ABI.
  spirv_opt_options_.set_preserve_spec_constants(true);
}

// Independently emitted tasks can assign different IDs to an identical helper
// because their globals and the set of callees differ. Give the largest
// helpers first choice of IDs so that a small optional callee doesn't shift
// an entire expensive body out of the exact-byte pool. Declarations and
// literal operands remain local to each task.
void finalize_aot_function_layout(std::vector<uint32_t> &words,
                                  spv_target_env env) {
  struct Helper {
    size_t begin;
    size_t end;
    size_t word_count;
  };
  struct Numbering {
    std::vector<uint32_t> ids;
    std::vector<size_t> offsets;
    std::vector<Helper> helpers;
    std::vector<uint32_t> entry_ids;
    struct Use {
      uint32_t count{};
      bool global{};
    };
    std::vector<Use> uses;
    size_t first_operand{0};
    std::vector<size_t> literals;
    size_t first_function{0};
    size_t instruction_offset{5};
    size_t helper_start{0};
    uint32_t next{1};
    uint32_t entry{0};
    bool in_helper{false};
    bool in_entry{false};

    uint32_t assign(uint32_t id) {
      if (!ids[id])
        ids[id] = next++;
      return ids[id];
    }

    void place_literals(std::vector<uint32_t> &words) {
      // Move only ordinary scalar constants whose uses are all in functions.
      // Lengths, initializers and decorated IDs stay at their original sites.
      size_t start = 0;
      std::vector<uint32_t> prefix;
      std::vector<size_t> movable;
      for (auto pos : literals) {
        auto &id = words[pos + 2];
        if (uses[id].global) {
          id = assign(id);
          continue;
        }
        if (movable.empty()) {
          start = pos;
          prefix.reserve(first_function - start);
        }
        prefix.insert(prefix.end(), words.begin() + start, words.begin() + pos);
        start = pos + (words[pos] >> 16);
        movable.push_back(pos);
      }
      if (movable.empty())
        return;
      prefix.insert(prefix.end(), words.begin() + start, words.begin() + first_function);
      // Preserve helper numbering first. Prioritize frequently referenced
      // constants next so that a new literal changes fewer entry operands.
      // Break ties by type and exact bits, never by the original object ID.
      std::sort(movable.begin(), movable.end(), [&](size_t a, size_t b) {
        auto x = words[a + 2], y = words[b + 2];
        if (ids[x] || ids[y])
          return ids[x] && (!ids[y] || ids[x] < ids[y]);
        if (uses[x].count != uses[y].count)
          return uses[x].count > uses[y].count;
        if (words[a + 1] != words[b + 1])
          return words[a + 1] < words[b + 1];
        if (words[a] != words[b])
          return words[a] < words[b];
        return std::lexicographical_compare(
            words.begin() + a + 3, words.begin() + a + (words[a] >> 16),
            words.begin() + b + 3, words.begin() + b + (words[b] >> 16));
      });
      for (auto pos : movable) {
        words[pos + 2] = assign(words[pos + 2]);
        const auto end = pos + (words[pos] >> 16);
        prefix.insert(prefix.end(), words.begin() + pos, words.begin() + end);
      }
      std::copy(prefix.begin(), prefix.end(), words.begin() + first_function - prefix.size());
    }
  } state;
  state.ids.resize(words.at(3));
  state.uses.resize(state.ids.size());

  auto collect = [](void *data, const spv_parsed_instruction_t *inst) {
    auto &s = *static_cast<Numbering *>(data);
    if (inst->opcode == spv::OpEntryPoint) {
      if (s.entry)  // This numbering applies to single-entry task modules.
        return SPV_REQUESTED_TERMINATION;
      s.entry = inst->words[2];
    } else if (inst->opcode == spv::OpFunction) {
      if (!s.first_function) {
        s.first_function = s.instruction_offset;
        s.first_operand = s.offsets.size();
      }
      s.in_entry = inst->result_id == s.entry;
      s.in_helper = !s.in_entry;
      if (s.in_helper) {
        s.helper_start = s.instruction_offset;
        s.helpers.push_back({s.offsets.size(), 0, 0});
      }
    }
    for (uint16_t n = 0; n < inst->num_operands; ++n) {
      const auto &operand = inst->operands[n];
      // These are the five concrete ID kinds in the SPIRV-Tools grammar.
      if (operand.type < SPV_OPERAND_TYPE_ID || operand.type > SPV_OPERAND_TYPE_SCOPE_ID)
        continue;
      const uint32_t id = inst->words[operand.offset];
      if (!id || id >= s.ids.size() || operand.num_words != 1)
        return SPV_ERROR_INVALID_BINARY;
      if (!s.first_function) {
        if (operand.type != SPV_OPERAND_TYPE_RESULT_ID) {
          s.uses[id].global = true;
        } else if (inst->opcode == spv::OpConstant ||
                   inst->opcode == spv::OpConstantTrue ||
                   inst->opcode == spv::OpConstantFalse) {
          s.literals.push_back(s.instruction_offset);
          continue;  // Assign the result when placing its declaration.
        }
      } else {
        ++s.uses[id].count;
      }
      if (s.in_entry && operand.type == SPV_OPERAND_TYPE_RESULT_ID)
        s.entry_ids.push_back(id);
      s.offsets.push_back(s.instruction_offset + operand.offset);
    }
    s.instruction_offset += inst->num_words;
    if (inst->opcode == spv::OpFunctionEnd)
      s.in_entry = false;
    if (inst->opcode == spv::OpFunctionEnd && s.in_helper) {
      auto &helper = s.helpers.back();
      helper.end = s.offsets.size();
      helper.word_count = s.instruction_offset - s.helper_start;
      s.in_helper = false;
    }
    return SPV_SUCCESS;
  };
  spvtools::Context context(env);
  if (spvBinaryParse(context.CContext(), &state, words.data(), words.size(),
                     nullptr, collect, nullptr) != SPV_SUCCESS || state.helpers.empty())
    return;
  std::stable_sort(state.helpers.begin(), state.helpers.end(),
                   [](const Helper &a, const Helper &b) {
                     return a.word_count > b.word_count;
                   });
  for (const auto &helper : state.helpers) {
    for (size_t i = helper.begin; i < helper.end; ++i)
      state.assign(words[state.offsets[i]]);
  }
  // A changed literal can add or remove a global declaration. Keep that
  // change out of every SSA definition and use in the entry body.
  for (auto id : state.entry_ids)
    state.assign(id);
  auto rename = [&](size_t i) {
    auto &id = words[state.offsets[i]];
    id = state.assign(id);
  };
  for (size_t i = 0; i < state.first_operand; ++i)
    rename(i);
  state.place_literals(words);
  for (size_t i = state.first_operand; i < state.offsets.size(); ++i)
    rename(i);
  words[3] = state.next;
}

namespace {

std::string skipped_passes_summary(int spv_opt_level,
                                   bool skip_loop_unroll,
                                   const std::vector<std::string> &passes) {
  if (spv_opt_level <= 0) {
    return "all(opt_level=0)";
  }
  std::vector<std::string> skipped = passes;
  if (spv_opt_level >= 3 && skip_loop_unroll &&
      std::find(skipped.begin(), skipped.end(), "LoopUnroll") ==
          skipped.end()) {
    skipped.push_back("LoopUnroll(spirv_skip_loop_unroll)");
  }
  if (skipped.empty()) {
    return "none";
  }
  std::sort(skipped.begin(), skipped.end());
  return fmt::format("[{}]", fmt::join(skipped, ","));
}

std::string task_skipped_passes_summary(
    int requested_spv_opt_level,
    int effective_spv_opt_level,
    bool adaptive_quick,
    bool skip_loop_unroll,
    const std::vector<std::string> &passes) {
  auto summary = skipped_passes_summary(effective_spv_opt_level,
                                        skip_loop_unroll, passes);
  if (!adaptive_quick) {
    return summary;
  }
  return fmt::format("adaptive_quick({}->{}, {})", requested_spv_opt_level,
                     effective_spv_opt_level, summary);
}

bool snode_chain_contains_pointer(const SNode *snode) {
  for (auto *sn = snode; sn != nullptr; sn = sn->parent) {
    if (sn->type == SNodeType::pointer) {
      return true;
    }
  }
  return false;
}

bool snode_chain_contains_sparse(const SNode *snode) {
  for (auto *sn = snode; sn != nullptr; sn = sn->parent) {
    if (sn->type == SNodeType::pointer || sn->type == SNodeType::bitmasked ||
        sn->type == SNodeType::dynamic || sn->type == SNodeType::hash) {
      return true;
    }
  }
  return false;
}

bool has_node_allocator_pool_bind(const TaskAttributes &attribs) {
  for (const auto &bind : attribs.buffer_binds) {
    if (bind.buffer.type == TaskAttributes::BufferType::NodeAllocatorPool) {
      return true;
    }
  }
  return false;
}

bool should_use_adaptive_quick_opt(const OffloadedStmt *stmt,
                                   std::size_t spirv_words,
                                   int threshold_words) {
  if (stmt->task_type == OffloadedTaskType::listgen ||
      is_clear_list_task(stmt)) {
    return true;
  }
  return threshold_words > 0 &&
         spirv_words <= static_cast<std::size_t>(threshold_words);
}

std::unique_ptr<spvtools::Optimizer> make_optimizer(
    spv_target_env target_env,
    int spv_opt_level,
    bool skip_loop_unroll,
    const std::vector<std::string> &disabled_passes,
    bool unified_shader) {
  // SPIRV-Tools consumes registered passes during Run(), including partially
  // consumed state on failure. Each task needs its own optimizer so neither
  // compilation order nor worker-thread reuse can silently skip passes.
  auto opt = std::make_unique<spvtools::Optimizer>(target_env);
  opt->SetMessageConsumer(spriv_message_consumer);
  std::unordered_set<std::string> disabled(disabled_passes.begin(),
                                           disabled_passes.end());
  auto enabled = [&disabled](const char *name) {
    return disabled.find(name) == disabled.end();
  };
  if (spv_opt_level >= 1) {
    // Tier 1: basic cleanup.
    if (enabled("WrapOpKill"))
      opt->RegisterPass(spvtools::CreateWrapOpKillPass());
    if (enabled("DeadBranchElim"))
      opt->RegisterPass(spvtools::CreateDeadBranchElimPass());
    if (enabled("AggressiveDCE"))
      opt->RegisterPass(spvtools::CreateAggressiveDCEPass());
  }
  if (spv_opt_level >= 2) {
    // Tier 2: general optimization.
    if (enabled("InlineExhaustive"))
      opt->RegisterPass(spvtools::CreateInlineExhaustivePass());
    if (enabled("EliminateDeadFunctions"))
      opt->RegisterPass(spvtools::CreateEliminateDeadFunctionsPass());
    if (enabled("PrivateToLocal"))
      opt->RegisterPass(spvtools::CreatePrivateToLocalPass());
    if (enabled("LocalSingleBlockLoadStoreElim"))
      opt->RegisterPass(spvtools::CreateLocalSingleBlockLoadStoreElimPass());
    if (enabled("LocalSingleStoreElim"))
      opt->RegisterPass(spvtools::CreateLocalSingleStoreElimPass());
    if (enabled("ScalarReplacement"))
      opt->RegisterPass(spvtools::CreateScalarReplacementPass());
    if (enabled("LocalAccessChainConvert"))
      opt->RegisterPass(spvtools::CreateLocalAccessChainConvertPass());
    if (enabled("LocalMultiStoreElim"))
      opt->RegisterPass(spvtools::CreateLocalMultiStoreElimPass());
    if (enabled("CCP"))
      opt->RegisterPass(spvtools::CreateCCPPass());
  }
  if (spv_opt_level >= 3) {
    // Tier 3: aggressive optimization.
    if (enabled("MergeReturn"))
      opt->RegisterPass(spvtools::CreateMergeReturnPass());
    // This controls SPIR-V loops carrying an Unroll hint; Python ti.static
    // expansion has already happened. Keep it independently diagnosable.
    if (!skip_loop_unroll && enabled("LoopUnroll"))
      opt->RegisterPass(spvtools::CreateLoopUnrollPass(true));
    if (enabled("RedundancyElimination"))
      opt->RegisterPass(spirv::create_scoped_redundancy_elimination_pass());
    if (enabled("CombineAccessChains"))
      opt->RegisterPass(spvtools::CreateCombineAccessChainsPass());
    if (enabled("Simplification"))
      opt->RegisterPass(spvtools::CreateSimplificationPass());
    if (enabled("SSARewrite"))
      opt->RegisterPass(spvtools::CreateSSARewritePass());
    if (enabled("VectorDCE"))
      opt->RegisterPass(spvtools::CreateVectorDCEPass());
    if (enabled("DeadInsertElim"))
      opt->RegisterPass(spvtools::CreateDeadInsertElimPass());
    if (enabled("IfConversion"))
      opt->RegisterPass(spvtools::CreateIfConversionPass());
    if (enabled("CopyPropagateArrays"))
      opt->RegisterPass(spvtools::CreateCopyPropagateArraysPass());
    if (enabled("ReduceLoadSize"))
      opt->RegisterPass(spvtools::CreateReduceLoadSizePass());
    if (enabled("BlockMerge"))
      opt->RegisterPass(spvtools::CreateBlockMergePass());
  }
  // CCP and simplification can expose literal conditions after the first
  // dead-branch pass. Finish these while the optimizer is live, before the
  // unified shader is cached and bound to any particular array layout.
  if (unified_shader && spv_opt_level >= 2 && enabled("DeadBranchElim"))
    opt->RegisterPass(spvtools::CreateDeadBranchElimPass());
  return opt;
}

}  // namespace

void KernelCodegen::run(TaichiKernelAttributes &kernel_attribs,
                        std::vector<std::vector<uint32_t>> &generated_spirv) {
  auto *root = params_.ir_root->as<Block>();
  auto &tasks = root->statements;
  const int n = static_cast<int>(tasks.size());

  // Per-task results, indexed by task_id so iteration order matches the
  // serial path even when codegen runs on worker threads.
  struct TaskOut {
    std::vector<uint32_t> spv;
    TaskAttributes attribs;
    bool has_spv_stats{false};
    SpvStats spv_stats;
    std::unordered_map<std::vector<int>,
                       irpass::ExternalPtrAccess,
                       hashing::Hasher<std::vector<int>>>
        arr_access;
    std::unordered_map<std::vector<int>,
                       irpass::ExternalPtrAccess,
                       hashing::Hasher<std::vector<int>>>
        grad_arr_access;
  };
  std::vector<TaskOut> outs(n);
  // All tasks read the same kernel layout snapshot, including concurrent workers.
  std::unordered_map<int, int> snode_to_root;
  for (size_t root_id = 0; root_id < params_.compiled_structs.size(); ++root_id) {
    for (const auto &node : params_.compiled_structs[root_id].snode_descriptors)
      snode_to_root[node.first] = static_cast<int>(root_id);
  }

  ShaderBodyPlans body_plans;
  if (params_.omit_value_names) {
    for (const auto &task : tasks)
      collect_shader_body_plans(task.get(), body_plans);
  }
  // V2 (2026-04-26): per-task SPIR-V emission + spvtools::Optimizer::Run
  // are independent (no shared mutable state across tasks; ctx_attribs_
  // is read-only inside TaskCodegen, mutated only in the post-loop
  // aggregation below). The lambda is thread-safe: each invocation
  // constructs its own TaskCodegen, IRBuilder and Optimizer.
  auto run_task = [&, this](int i) {
    TaskCodegen::Params tp{params_.compiled_structs, snode_to_root, body_plans};
    tp.task_ir = tasks[i]->as<OffloadedStmt>();
    tp.task_id_in_kernel = i;
    tp.ctx_attribs = &ctx_attribs_;
    tp.ti_kernel_name = fmt::format("{}_{}", params_.ti_kernel_name, i);
    tp.arch = params_.arch;
    tp.caps = &params_.caps;
    tp.bitmasked_clear_data_on_deactivate =
        params_.bitmasked_clear_data_on_deactivate;
    tp.listgen_subgroup_ballot = params_.listgen_subgroup_ballot;
    tp.listgen_reuse = params_.vulkan_listgen_reuse;
    tp.omit_value_names = params_.omit_value_names;
    tp.cas32_add_zero = params_.cas32_add_zero;
    tp.preserve_float_roundtrips = params_.preserve_float_roundtrips;
    if (params_.arch == Arch::vulkan)
      tp.vulkan_stack_limit = params_.vulkan_stack_limit;
    tp.compute_units = params_.compute_units;
    tp.subgroup_size = params_.subgroup_size;

    TaskCodegen cgen(tp);
    auto task_res = [&]() {
      TI_COMPILE_PROFILER("cpp.compile.spirv.emit_task");
      return cgen.run();
    }();

    auto optimized_spv = std::move(task_res.spirv_code);
    const size_t before_words = optimized_spv.size();
    const auto before_counts = params_.vulkan_spv_stats
                                   ? count_diagnostic_opcodes(optimized_spv)
                                   : DiagnosticOpcodeCounts{};
    int task_spv_opt_level = params_.spv_opt_level;
    bool adaptive_quick = false;
    if (params_.spirv_adaptive_opt && task_spv_opt_level > 1 &&
        should_use_adaptive_quick_opt(tp.task_ir, before_words,
                                      params_.spirv_adaptive_opt_threshold)) {
      task_spv_opt_level = 0;
      adaptive_quick = true;
    }
    bool opt_run = false;
    bool opt_ok = true;
    double opt_us = 0.0;

    if (task_spv_opt_level > 0) {
      TI_COMPILE_PROFILER("cpp.compile.spirv.optimize_task");
      opt_run = true;
      auto opt_begin = std::chrono::steady_clock::now();
      auto opt =
          make_optimizer(target_env_, task_spv_opt_level,
                         params_.skip_loop_unroll, params_.disabled_passes,
                         params_.arch == Arch::vulkan && params_.omit_value_names &&
                             !params_.kernel->ir_is_ast() &&
                             params_.kernel->has_persistent_cache_source());
      opt_ok = opt->Run(optimized_spv.data(), optimized_spv.size(),
                        &optimized_spv, spirv_opt_options_);
      if (params_.vulkan_spv_stats) {
        opt_us = std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - opt_begin)
                     .count();
      }
      TI_WARN_IF(!opt_ok, "SPIRV optimization failed");
    }

    if (params_.omit_value_names && task_res.has_function_units && opt_ok)
      finalize_aot_function_layout(optimized_spv, target_env_);

    TI_TRACE("SPIRV-Tools-opt: binary size, before={}, after={}",
             before_words, optimized_spv.size());

    if (params_.vulkan_spv_stats) {
      outs[i].has_spv_stats = true;
      auto &stats = outs[i].spv_stats;
      stats.kernel_name = params_.ti_kernel_name;
      stats.task_id = i;
      stats.task_name = tp.ti_kernel_name;
      stats.task_type = offloaded_task_type_name(tp.task_ir->task_type);
      stats.snode_id = tp.task_ir->snode ? tp.task_ir->snode->id : -1;
      stats.listgen_related =
          tp.task_ir->task_type == OffloadedTaskType::listgen ||
          task_res.task_attribs.sparse_list_op ==
              TaskAttributes::kSparseListOpListgen;
      stats.pointer_related =
          snode_chain_contains_pointer(tp.task_ir->snode) ||
          has_node_allocator_pool_bind(task_res.task_attribs);
      stats.sparse_related =
          stats.listgen_related || stats.pointer_related ||
          snode_chain_contains_sparse(tp.task_ir->snode);
      stats.opt_run = opt_run;
      stats.opt_ok = opt_ok;
      stats.before_words = before_words;
      stats.after_words = optimized_spv.size();
      const auto after_counts = count_diagnostic_opcodes(optimized_spv);
      stats.ray_query_initialize_before = before_counts.ray_query_initialize;
      stats.ray_query_initialize_after = after_counts.ray_query_initialize;
      stats.ray_query_getter_before = before_counts.ray_query_getter;
      stats.ray_query_getter_after = after_counts.ray_query_getter;
      stats.cooperative_matrix_load_before =
          before_counts.cooperative_matrix_load;
      stats.cooperative_matrix_load_after = after_counts.cooperative_matrix_load;
      stats.cooperative_matrix_mul_add_before =
          before_counts.cooperative_matrix_mul_add;
      stats.cooperative_matrix_mul_add_after =
          after_counts.cooperative_matrix_mul_add;
      stats.cooperative_matrix_store_before =
          before_counts.cooperative_matrix_store;
      stats.cooperative_matrix_store_after =
          after_counts.cooperative_matrix_store;
      stats.function_variable_before = before_counts.function_variable;
      stats.function_variable_after = after_counts.function_variable;
      stats.phi_before = before_counts.phi;
      stats.phi_after = after_counts.phi;
      stats.opt_us = opt_us;
      stats.skipped_passes = task_skipped_passes_summary(
          params_.spv_opt_level, task_spv_opt_level, adaptive_quick,
          params_.skip_loop_unroll, params_.disabled_passes);
    }

    outs[i].spv = std::move(optimized_spv);
    outs[i].attribs = std::move(task_res.task_attribs);
    outs[i].arr_access = std::move(task_res.arr_access);
    outs[i].grad_arr_access = std::move(task_res.grad_arr_access);
  };

  // Single-task kernels always go through the serial path: thread-spawn
  // overhead dwarfs any potential gain.
  // V8.b (2026-04-26): also bypass the inner pool when the outer
  // compile_kernels worker is already saturating cores. Symmetric with
  // V7's LLVM path; see compile_doc/优化总规划.md §3.5.
  const bool use_parallel = params_.parallel_codegen && n >= 2 &&
                            !(params_.compile_dag_scheduler &&
                              Program::in_compile_kernels_worker());
  if (use_parallel) {
    const int n_workers = std::max(1, std::min(n, params_.num_compile_threads));
    // Fan out tasks in chunks of n_workers; each chunk's std::async
    // futures join before the next chunk starts. This caps live worker
    // threads at n_workers and keeps memory footprint bounded.
    std::vector<std::future<void>> futs;
    futs.reserve(n_workers);
    int i = 0;
    while (i < n) {
      const int end = std::min(n, i + n_workers);
      futs.clear();
      for (int j = i; j < end; ++j) {
        futs.emplace_back(
            std::async(std::launch::async, [&run_task, j]() { run_task(j); }));
      }
      for (auto &f : futs) {
        f.get();
      }
      i = end;
    }
  } else {
    for (int i = 0; i < n; ++i) {
      run_task(i);
    }
  }

  if (params_.vulkan_spv_stats) {
    last_run_stats_.clear();
    const int capacity = std::max(0, params_.vulkan_spv_stats_capacity);
    last_run_stats_.reserve(std::min(n, capacity));
    for (int i = 0; i < n; ++i) {
      if (!outs[i].has_spv_stats) {
        continue;
      }
      const auto &s = outs[i].spv_stats;
      if (!spv_stats_filter_accepts(params_.vulkan_spv_stats_filter, s)) {
        continue;
      }
      if (static_cast<int>(last_run_stats_.size()) >= capacity) {
        continue;
      }
      SpvStats retained = s;
      if (retained.skipped_passes.empty()) {
        retained.skipped_passes = skipped_passes_summary(
            params_.spv_opt_level, params_.skip_loop_unroll,
            params_.disabled_passes);
      }
      last_run_stats_.push_back(std::move(retained));
    }
    publish_last_spv_stats(last_run_stats_);
    append_spv_stats_json_line(params_.ti_kernel_name, last_run_stats_);
    if (params_.vulkan_spv_stats_to_stderr) {
      log_spv_stats_to_stderr(params_.ti_kernel_name, last_run_stats_);
    }
  }

  // Aggregate results sequentially in task order.
  for (int i = 0; i < n; ++i) {
    for (auto &[id, access] : outs[i].arr_access) {
      for (auto &arr_access_element : ctx_attribs_.arr_access) {
        if (arr_access_element.first == id) {
          arr_access_element.second = arr_access_element.second | access;
        }
      }
    }
    for (auto &[id, access] : outs[i].grad_arr_access) {
      for (auto &arr_access_element : ctx_attribs_.grad_arr_access) {
        if (arr_access_element.first == id) {
          arr_access_element.second = arr_access_element.second | access;
        }
      }
    }
    kernel_attribs.tasks_attribs.push_back(std::move(outs[i].attribs));
    generated_spirv.push_back(std::move(outs[i].spv));
  }
  kernel_attribs.ctx_attribs = std::move(ctx_attribs_);
  kernel_attribs.name = params_.ti_kernel_name;
}

}  // namespace spirv
}  // namespace taichi::lang
