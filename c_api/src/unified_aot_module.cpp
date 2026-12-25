#include "unified_aot_module.h"

#include <algorithm>
#include <optional>
#include <set>
#include <unordered_map>

#include "llvm/Config/llvm-config.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "taichi_core_impl.h"
#include "argument_binding.h"
#include "taichi/analysis/gather_snode_tree_dependencies.h"
#include "taichi/analysis/host_range_bounds.h"
#include "taichi/aot/graph_artifact.h"
#include "taichi/aot/specialization.h"
#include "taichi/codegen/llvm/unified_kernel_reader.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/stmt_use_index.h"
#include "taichi/ir/transforms.h"
#include "taichi/program/kernel.h"
#include "taichi/program/program.h"
#include "taichi/runtime/llvm/aot_artifact_integrity.h"
#include "taichi/runtime/llvm/aot_unit_blocks.h"
#include "taichi/runtime/llvm/aot_graph_data.h"
#include "taichi/runtime/llvm/aot_snode_relocation.h"
#include "taichi/runtime/llvm/array_layout_abi.h"
#include "taichi/runtime/program_impls/llvm/llvm_program.h"
#include "taichi/struct/dense_snode_schema.h"
#include "taichi/system/profiler.h"
#include "taichi/util/environ_config.h"
#ifdef TI_WITH_CUDA
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/runtime/cuda/kernel_launcher.h"
#endif
#ifdef TI_WITH_VULKAN
#include "taichi/codegen/spirv/compiled_kernel_data.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/runtime/gfx/aot_graph_data.h"
#include "taichi/runtime/gfx/aot_module_loader_impl.h"
#include "taichi/runtime/gfx/descriptor_binding.h"
#include "taichi/runtime/gfx/aot_snode_resources.h"
#endif

using taichi::lang::Program;

Program &Runtime::get_unified_compiler() {
  if (!unified_compiler) {
    // Prepared kernels launch on this Runtime's executor.
    unified_compiler = std::make_shared<Program>(arch, /*compile_only=*/true);
  }
  return *unified_compiler;
}

namespace capi {
using namespace taichi::lang;
using taichi::Arch;
using taichi::arch_name;
using taichi::uint64;
using taichi::io::VirtualDir;
namespace {
using ArrayPaths = std::vector<std::vector<int>>;

template <typename BackendKernel>
class DeferredLayoutKernel final : public BackendKernel, public DeferredArrayLayouts {
 public:
  template <typename... Args>
  DeferredLayoutKernel(ArrayPaths proven, std::function<ArrayPaths()> load_layouts, Args &&...args)
      : BackendKernel(std::forward<Args>(args)...),
        proven_(std::move(proven)), load_layouts_(std::move(load_layouts)) {}

  bool supports_affine_array(const std::vector<int> &path) override {
    // An unrelated compact or unused parameter cannot invalidate the proof
    // for this path. Keep the target pass for unresolved accesses only.
    if (std::binary_search(proven_.begin(), proven_.end(), path))
      return true;
    std::call_once(once_, [&] {
      TI_COMPILE_PROFILER("cpp.unified.prepare.lower_array_layouts");
      layouts_ = load_layouts_();
      load_layouts_ = {};
    });
    return std::binary_search(layouts_.begin(), layouts_.end(), path);
  }

 private:
  // Both lists are emitted in argument-path order by the dependency collector.
  const ArrayPaths proven_;
  std::once_flag once_;
  std::function<ArrayPaths()> load_layouts_;
  ArrayPaths layouts_;
};

const std::string &string_value(const liong::json::JsonValue &v) {
  return static_cast<const std::string &>(v);
}

std::string read(const VirtualDir &source, const std::string &path) {
  std::string bytes;
  if (!source.load_full(path, [&](size_t size) {
        bytes.resize(size);
        return bytes.data();
      }))
    throw aot::ArtifactLoadError("Incomplete unified LLVM library member " + path);
  return bytes;
}

bool is_digest(const std::string &value) {
  return value.size() == 64 &&
         value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

class SelectedDirectory final : public VirtualDir {
 public:
  SelectedDirectory(std::shared_ptr<const VirtualDir> archive, Arch arch)
      : archive_(std::move(archive)) {
    const auto index = liong::json::parse(read(*archive_, "unified_llvm.json"));
    if (index.is_arr()) {
      // Module.archive writes the same numerical units and records directly.
      // Definition packages address the records through their content table.
      direct_ = true;
      for (const auto &row : index.elems()) {
        if (!entries.emplace(string_value(row["key"]), string_value(row["value"])).second)
          throw aot::ArtifactLoadError("Duplicate unified LLVM entry");
      }
    } else {
      const int version = int(index["version"]);
      if (version < 1 || version > 5)
        throw aot::ArtifactLoadError("Unsupported unified LLVM index");
      const auto &base = version >= 2 ? index : index["base"];
      for (auto name : {"entries", "members"}) {
        auto &table = std::string(name) == "entries" ? entries : members_;
        for (const auto &[key, value] : base[name].fields())
          table.emplace(key, string_value(value));
      }
      if (version == 4) {
        if (!index["value_bindings"].is_obj())
          throw aot::ArtifactLoadError("Invalid unified value function table");
        for (const auto &[helper, rows] : index["value_bindings"].fields()) {
          if (!rows.is_arr())
            throw aot::ArtifactLoadError("Invalid unified value function group");
          for (const auto &row : rows.elems()) {
            if (!row.is_arr() || row.size() != 3)
              throw aot::ArtifactLoadError("Invalid unified value function row");
            const auto &from = string_value(row[size_t(0)]);
            const auto &to = string_value(row[size_t(1)]);
            if (!is_digest(from) || !is_digest(to) || !row[size_t(2)].is_arr())
              throw aot::ArtifactLoadError("Invalid unified value function binding");
            value_units_.insert(to);
            for (const auto &item : row[size_t(2)].elems()) {
              const auto &name = string_value(item);
              if (!entries.count(name) || !helper_bindings_[name].emplace(from, to).second)
                throw aot::ArtifactLoadError("Conflicting unified value function binding");
            }
          }
        }
      }
      if (version == 5) {
        const auto implementations = liong::json::parse(read(*archive_, "value_implementations.json"));
        if (!implementations.is_obj())
          throw aot::ArtifactLoadError("Invalid unified value implementations");
        if (implementations.size() != 0) {
          const auto routes = liong::json::parse(read(*archive_, "value_routes.json"));
          for (const auto &[helper, variants] : implementations.fields()) {
            if (!variants.is_obj() || !routes.is_obj() || !routes.obj.inner.count(helper))
              throw aot::ArtifactLoadError("Unknown unified value function");
            const auto &abis = routes[helper];
            for (const auto &[abi, implementation] : variants.fields()) {
              const auto &digest = string_value(implementation);
              if (!is_digest(digest) || !abis.is_obj() || !abis.obj.inner.count(abi))
                throw aot::ArtifactLoadError("Invalid unified value function implementation");
              value_units_.insert(digest);
              const auto &slots = abis[abi];
              if (!slots.is_obj())
                throw aot::ArtifactLoadError("Invalid unified value function slots");
              for (const auto &[slot, symbols] : slots.fields()) {
                if (!is_digest(slot) || !symbols.is_arr())
                  throw aot::ArtifactLoadError("Invalid unified value function slot");
                if (slot == digest)
                  continue;
                for (const auto &symbol : symbols.elems()) {
                  const auto &name = string_value(symbol);
                  if (!entries.count(name) || !helper_bindings_[name].emplace(slot, digest).second)
                    throw aot::ArtifactLoadError("Conflicting unified value function binding");
                }
              }
            }
          }
        }
      }
      if (version >= 3)
        blocks_.index(index["unit_blocks"]);
      if (version == 1)
        apply_legacy_changes(index["targets"][arch_name(arch).c_str()]);
    }
    for (const auto &[name, digest] : entries)
      if (!is_digest(digest))
        throw aot::ArtifactLoadError("Invalid unified LLVM root digest");
    for (const auto &[name, file] : members_)
      if (file.compare(0, 8, "records/") != 0 || !is_digest(file.substr(8)))
        throw aot::ArtifactLoadError("Invalid unified LLVM record digest");
    const auto abi = liong::json::parse(read(*this, "unified_abi.json"));
    for (const auto &row : abi.elems()) {
      auto digest = string_value(row["value"]);
      if (!is_digest(digest) ||
          !signatures.emplace(string_value(row["key"]), std::move(digest)).second)
        throw aot::ArtifactLoadError("Invalid unified LLVM entry signature");
    }
    size_t size;
    if (get_file_size("unified_absent_inputs.json", size)) {
      const auto inputs = liong::json::parse(read(*this, "unified_absent_inputs.json"));
      for (const auto &[device, records] : inputs.fields()) {
        if (device != arch_name(arch))
          continue;
        for (const auto &[symbol, slots] : records.fields()) {
          if (!entries.count(symbol))
            throw aot::ArtifactLoadError("Unknown entry in device resource declarations");
          for (const auto &slot : slots.elems())
            absent_inputs_[symbol].push_back(int(slot));
        }
      }
    }
  }

 private:
  LLVM::AotUnitBlocks blocks_;
  std::set<std::string> value_units_;
  std::map<std::string, std::map<std::string, std::string>> helper_bindings_;

  void apply_legacy_changes(const liong::json::JsonValue &changes) {
    for (const auto &change : changes.elems()) {
      const auto &path = change[size_t(0)];
      if (path.size() != 2 || (change.size() != 1 && change.size() != 2))
        throw aot::ArtifactLoadError("Invalid unified LLVM index change");
      const auto &name = string_value(path[size_t(0)]);
      if (name != "entries" && name != "members")
        throw aot::ArtifactLoadError("Unknown unified LLVM index table");
      auto &table = name == "entries" ? entries : members_;
      const auto &key = string_value(path[size_t(1)]);
      if (change.size() == 1)
        table.erase(key);
      else
        table[key] = string_value(change[size_t(1)]);
    }
  }

 public:
  bool get_file_size(const std::string &path, size_t &size) const override {
    if (direct_)
      return archive_->get_file_size(path, size);
    auto it = members_.find(path);
    return it != members_.end() && archive_->get_file_size(it->second, size);
  }
  bool load_full(const std::string &path, const Allocate &allocate) const override {
    if (direct_)
      return archive_->load_full(path, allocate);
    auto it = members_.find(path);
    if (it == members_.end())
      return false;
    void *data = nullptr;
    size_t length = 0;
    if (!archive_->load_full(it->second, [&](size_t n) {
          length = n;
          return data = allocate(n);
        }))
      return false;
    if (LLVM::aot_artifact_sha256(llvm::StringRef(static_cast<const char *>(data),
                                                 length)) != it->second.substr(8))
      throw aot::ArtifactLoadError("Changed unified LLVM record " + path);
    return true;
  }
  size_t load_file(const std::string &path, void *data, size_t size) const override {
    if (direct_)
      return archive_->load_file(path, data, size);
    auto it = members_.find(path);
    if (it == members_.end())
      return 0;
    // Verify a record against its content-addressed destination even when a
    // caller requests a prefix of it.
    auto bytes = read(*archive_, it->second);
    if (LLVM::aot_artifact_sha256(bytes) != it->second.substr(8))
      throw aot::ArtifactLoadError("Changed unified LLVM record " + path);
    auto count = std::min(size, bytes.size());
    if (count)
      std::memcpy(data, bytes.data(), count);
    return count;
  }
  bool is_immutable() const override { return archive_->is_immutable(); }
  std::string unit(const std::string &digest) const {
    if (value_units_.count(digest))
      return read(*archive_, "value_functions/" + digest + ".bc");
    if (auto *loc = blocks_.find(digest))
      return blocks_.read(*archive_, *loc);
    return read(*archive_, "code_units/" + digest + ".bc");
  }
  // Imported helpers are verified by the LLVM reader against their call target.
  std::string root_unit(const std::string &digest) const {
    auto bytes = unit(digest);
    if (LLVM::aot_artifact_sha256(bytes) != digest)
      throw aot::ArtifactLoadError("Changed unified LLVM numerical unit " + digest);
    return bytes;
  }
  std::shared_ptr<const LLVM::UnifiedSignature> signature(const std::string &name) const {
    const auto &digest = signatures.at(name);
    std::lock_guard<std::mutex> lock(signature_mutex_);
    const bool cache = is_immutable();
    auto found = decoded_.find(digest);
    if (found != decoded_.end())
      return found->second;
    auto bytes = read(*this, "signatures/" + digest + ".json");
    if (LLVM::aot_artifact_sha256(bytes) != digest)
      throw aot::ArtifactLoadError("Changed unified LLVM entry signature");
    auto result = std::make_shared<LLVM::UnifiedSignature>();
    result->digest = digest;
    auto &description = result->description;
    description = liong::json::parse_complete(bytes);
    if (description.obj.inner.count("parameter_types")) {
      const auto &types = description["parameter_types"];
      if (!types.is_arr())
        throw aot::ArtifactLoadError("Invalid unified parameter dictionary");
      for (const auto &ref : types.elems()) {
        const auto &key = string_value(ref);
        if (!is_digest(key))
          throw aot::ArtifactLoadError("Invalid unified parameter digest");
        auto parameter = parameters_.find(key);
        if (parameter != parameters_.end()) {
          result->parameters.push_back(parameter->second);
          continue;
        }
        auto raw = read(*this, "signatures/parameters/" + key + ".json");
        if (LLVM::aot_artifact_sha256(raw) != key)
          throw aot::ArtifactLoadError("Changed unified parameter description");
        auto value = std::make_shared<CallableBase::Parameter>();
        liong::json::deserialize(liong::json::parse_complete(raw), *value, true);
        if (cache)
          parameters_.emplace(key, value);
        result->parameters.push_back(std::move(value));
      }
    }
    if (cache)
      decoded_.emplace(digest, result);
    return result;
  }
  std::map<std::string, std::string> entries, signatures;
  const std::map<std::string, std::string> &bindings(const std::string &name) const {
    static const std::map<std::string, std::string> empty;
    auto it = helper_bindings_.find(name);
    return it == helper_bindings_.end() ? empty : it->second;
  }
  std::string identity(const std::string &name) const {
    const auto &root = entries.at(name);
    const auto &selected = bindings(name);
    if (selected.empty()) return root;
    std::string key = root;
    for (const auto &[slot, digest] : selected) key += slot + digest;
    return LLVM::aot_artifact_sha256(key);
  }
  const std::vector<int> &absent_inputs(const std::string &symbol) const {
    static const std::vector<int> empty;
    auto it = absent_inputs_.find(symbol);
    return it == absent_inputs_.end() ? empty : it->second;
  }
 private:
  mutable std::mutex signature_mutex_;
  mutable std::map<std::string, std::shared_ptr<const CallableBase::Parameter>> parameters_;
  mutable std::map<std::string, std::shared_ptr<const LLVM::UnifiedSignature>> decoded_;
  bool direct_{false};
  std::map<std::string, std::vector<int>> absent_inputs_;
  std::shared_ptr<const VirtualDir> archive_;
  std::map<std::string, std::string> members_;
};

using Facts = std::map<std::vector<int>, int>;
// For each forwarded scalar, remember only proofs made with that scalar
// unbound. The other facts must match exactly. specialized_ owns the kernels.
using ForwardedScalars = std::map<std::vector<int>, std::map<Facts, aot::Kernel *>>;
using LayoutWords = std::map<uint32_t, uint32_t>;
enum class LayoutRole { pitch, addressing_mode };
using LayoutReads = std::map<std::vector<int>, LayoutRole>;

struct SpecializationReads {
  std::set<std::vector<int>> paths;
  std::map<int, LLVM::UnifiedArgumentReads::Guard> guards;
};

// A control-flow specialization produces one shader interface. Only the
// layout words that its tasks actually bind distinguish subsequent variants.
struct LayoutVariants {
  std::vector<std::pair<uint32_t, LayoutRole>> words;
  std::vector<std::pair<uint32_t, std::vector<int>>> descriptors;
  std::map<LayoutWords, std::unique_ptr<aot::Kernel>> kernels;
};

// Only an outer parallel loop with a single use of the descriptor extent can
// share code across work counts. Other uses (inner loops, indexing, device
// configuration or control flow) still participate in specialization.
std::set<Stmt *> cpu_dispatch_extents(Block *root) {
  std::set<Stmt *> extents;
  StmtUseIndex uses;
  for (const auto &stmt : root->statements) {
    auto *loop = stmt->cast<RangeForStmt>();
    if (!loop || loop->strictly_serialized || loop->model_block_dim ||
        !loop->device_options.empty())
      continue;
    auto *extent = loop->end->cast<ExternalTensorShapeAlongAxisStmt>();
    if (!extent || extent->axis != 0 || extent->parent != root || loop->begin == extent)
      continue;
    if (!uses.valid())
      uses.rebuild(root, root);
    const auto &users = uses.users(extent);
    if (users.size() == 1 && users.count(loop))
      extents.insert(extent);
  }
  return extents;
}

bool feeds_only_indices(Stmt *extent,
                        const StmtUseIndex &uses,
                        const std::set<Stmt *> *dispatch = nullptr);

bool ordinary_inner_range(RangeForStmt *loop) {
  return !loop->model_block_dim && loop->device_options.empty() &&
         !loop->one_to_one && !loop->is_bit_vectorized && !loop->reversed &&
         loop->range_hint.empty();
}

// Find descriptor reads feeding checked parallel bounds, including the
// product of spans in an ndrange. Additional loads in the loop body are
// checked separately against the same descriptor path.
std::set<Stmt *> parallel_dispatch_extents(Kernel &kernel,
                                           const CompileConfig &config) {
  auto *root = kernel.ir->as<Block>();
  if (config.debug || (kernel.autodiff_mode != AutodiffMode::kNone &&
                       kernel.autodiff_mode != AutodiffMode::kReverse))
    return {};

  // Check the source rank before resolving any host descriptor offsets.
  // Keep the existing CPU policy for direct leading extents.
  const bool cpu = arch_is_cpu(kernel.arch);
  const bool primal = kernel.autodiff_mode == AutodiffMode::kNone;
  auto ndarray_axis = [&](ExternalTensorShapeAlongAxisStmt *shape) {
    const auto param = kernel.nested_parameters.find(shape->arg_id);
    return shape->arg_id.size() == 1 && param != kernel.nested_parameters.end() &&
           param->second.ptype == ParameterType::kNdarray &&
           param->second.total_dim > param->second.element_shape.size() &&
           unsigned(shape->axis) < param->second.total_dim - param->second.element_shape.size();
  };
  bool candidate = false;
  bool has_range = false;
  bool coordinates = false;
  std::vector<RangeForStmt *> inner_ranges;
  for (const auto &stmt : root->statements) {
    if (auto *loop = stmt->cast<RangeForStmt>()) {
      has_range = true;
      if (primal) {
        for (const auto &child : loop->body->statements) {
          coordinates |= child->is<DecorationStmt>();
          auto *inner = child->cast<RangeForStmt>();
          if (!inner || !ordinary_inner_range(inner))
            continue;
          auto *width = inner->end->cast<ExternalTensorShapeAlongAxisStmt>();
          if (width && width->axis > 0 && ndarray_axis(width))
            inner_ranges.push_back(inner);
        }
      }
    } else if (auto *shape = stmt->cast<ExternalTensorShapeAlongAxisStmt>()) {
      if (!ndarray_axis(shape))
        return {};
      candidate |= !cpu || shape->axis > 0;
    }
  }
  const bool inspect_body = coordinates || !inner_ranges.empty();
  if ((!candidate && !inspect_body) || !has_range)
    return {};

  // Cooperative code can require a particular launch configuration or
  // shared allocation. Leave its full specialization policy intact.
  if (irpass::analysis::any_statement(root, [](Stmt *s) {
        auto *alloc = s->cast<AllocaStmt>();
        return s->is<InternalFuncStmt>() || s->is<GlobalThreadIndexStmt>() ||
               s->is<DynamicSharedPtrStmt>() || (alloc && alloc->is_shared);
      }))
    return {};

  // The portable reader reconstructs operators before ordinary type
  // checking. Use the same typed bounds and ABI as JIT offloading.
  irpass::type_check(root, config);
  StmtUseIndex uses;
  uses.rebuild(root, inspect_body ? nullptr : root);
  std::set<Stmt *> dispatch, extents;
  for (auto it = root->statements.rbegin(); it != root->statements.rend(); ++it) {
    auto *stmt = it->get();
    if (auto *loop = stmt->cast<RangeForStmt>()) {
      // Reverse AD keeps the outer parallel domain. Nested loops and all
      // adjoint storage remain outside this proof.
      if (!loop->strictly_serialized && !loop->model_block_dim &&
          !loop->one_to_one && loop->device_options.empty() &&
          describe_host_range_bounds(loop->begin, loop->end, kernel.args_type))
        dispatch.insert(loop);
      continue;
    }
    const auto &users = uses.users(stmt);
    if (users.empty() ||
        !std::all_of(users.begin(), users.end(),
                     [&](Stmt *user) { return dispatch.count(user); }))
      continue;
    dispatch.insert(stmt);
    if (auto *shape = stmt->cast<ExternalTensorShapeAlongAxisStmt>();
        shape && (!cpu || shape->axis > 0))
      extents.insert(stmt);
  }
  if (inspect_body && !dispatch.empty()) {
    // A direct reduction bound is an ordinary serial loop input. Preserve
    // exact specialization if this read escapes, or its parent is unchecked.
    for (auto *inner : inner_ranges) {
      if (dispatch.count(inner->parent->parent_stmt()) && uses.users(inner->end).size() == 1)
        extents.insert(inner->end);
    }
    // Ndarray iteration shares SSA values between the flat dispatch size
    // and coordinate reconstruction, including the leading dimension.
    if (coordinates) {
      for (const auto &stmt : root->statements) {
        auto *axis = stmt->cast<ExternalTensorShapeAlongAxisStmt>();
        if (axis && !dispatch.count(axis) && feeds_only_indices(axis, uses, &dispatch))
          extents.insert(axis);
      }
    }
  }
  return extents;
}

std::vector<int> shape_path(const ExternalTensorShapeAlongAxisStmt &extent) {
  auto path = extent.arg_id;
  path.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
  path.push_back(extent.axis);
  return path;
}

// The index comes from device data, so the comparison must execute on
// every invocation. Keep both operands live as in JIT. In particular, do
// not turn a failed bounds check into a promise about the index.
bool compares_loaded_index(Stmt *user, Stmt *extent) {
  auto *op = user->cast<BinaryOpStmt>();
  if (!op)
    return false;
  Stmt *index = nullptr;
  if (op->rhs == extent &&
      (op->op_type == BinaryOpType::cmp_lt || op->op_type == BinaryOpType::cmp_ge))
    index = op->lhs;
  if (op->lhs == extent &&
      (op->op_type == BinaryOpType::cmp_gt || op->op_type == BinaryOpType::cmp_le))
    index = op->rhs;
  auto *load = index ? index->cast<GlobalLoadStmt>() : nullptr;
  return load && load->src->is<ExternalPtrStmt>() &&
         load->src->ret_type.ptr_removed() == PrimitiveType::i32;
}

// An inner dimension can be read again to recover coordinates from the
// flat iteration index and to select a destination row. Follow every use
// through integer arithmetic. Addresses consume the index, not the value
// subsequently loaded or stored. Never delete or simplify the arithmetic.
bool feeds_only_indices(Stmt *extent,
                        const StmtUseIndex &uses,
                        const std::set<Stmt *> *dispatch) {
  // For a shared SSA value require both a checked dispatch and the
  // coordinate hint emitted by ndarray iteration. The hint alone says
  // nothing about other users, which must all be checked independently.
  bool reaches_dispatch = false;
  bool coordinate = false;
  std::vector<Stmt *> work{extent};
  std::set<Stmt *> visited;
  while (!work.empty()) {
    auto *stmt = work.back();
    work.pop_back();
    if (!visited.insert(stmt).second)
      continue;
    const auto &users = uses.users(stmt);
    if (users.empty())
      return false;
    for (auto *user : users) {
      if (auto *ptr = user->cast<ExternalPtrStmt>()) {
        if (std::find(ptr->indices.begin(), ptr->indices.end(), stmt) == ptr->indices.end())
          return false;
        continue;
      }
      if (dispatch) {
        if (dispatch->count(user)) {
          reaches_dispatch = true;
          continue;
        }
        if (auto *loop = user->cast<RangeForStmt>();
            loop && ordinary_inner_range(loop) && dispatch->count(loop->parent->parent_stmt()) &&
            (loop->begin == stmt || loop->end == stmt))
          continue;
        if (auto *hint = user->cast<DecorationStmt>();
            hint && hint->decoration.size() == 2 &&
            hint->decoration[0] == uint32_t(DecorationStmt::Decoration::kLoopUnique)) {
          coordinate = true;
          continue;
        }
        if (auto *cast = user->cast<UnaryOpStmt>();
            cast && cast->op_type == UnaryOpType::cast_value && cast->ret_type == PrimitiveType::i32) {
          work.push_back(cast);
          continue;
        }
      }
      auto *op = user->cast<BinaryOpStmt>();
      if (!op || op->is_bit_vectorized || op->ret_type != PrimitiveType::i32)
        return false;
      switch (op->op_type) {
        case BinaryOpType::add:
        case BinaryOpType::sub:
        case BinaryOpType::mul:
        case BinaryOpType::max:
        case BinaryOpType::floordiv:
          work.push_back(op);
          break;
        case BinaryOpType::div:
        case BinaryOpType::mod:
        case BinaryOpType::min:
          if (!dispatch)
            return false;
          work.push_back(op);
          break;
        default:
          return false;
      }
    }
  }
  return !dispatch || (reaches_dispatch && coordinate);
}

// Different reads of the same ABI word may have different consumers,
// including reads in nested blocks or introduced by an inlined helper.
using RuntimePaths = std::set<std::vector<int>>;

template <typename Observe>
RuntimePaths collect_runtime_paths(Block *root,
                                   const std::set<Stmt *> &dispatch,
                                   bool allow_index_checks,
                                   Observe observe) {
  RuntimePaths paths, exact;
  std::vector<ExternalTensorShapeAlongAxisStmt *> pending;
  bool has_check = false;
  irpass::analysis::gather_statements(root, [&](Stmt *stmt) {
    observe(stmt);
    if (auto *arg = stmt->cast<ArgLoadStmt>()) {
      if (!arg->is_ptr && arg->arg_id.size() > 1 && arg->ret_type == PrimitiveType::i32)
        exact.insert(arg->arg_id);
    } else if (auto *extent = stmt->cast<ExternalTensorShapeAlongAxisStmt>()) {
      if (dispatch.count(stmt))
        paths.insert(shape_path(*extent));
      else
        pending.push_back(extent);
    } else if (allow_index_checks && !has_check) {
      if (auto *op = stmt->cast<BinaryOpStmt>()) {
        has_check = (op->lhs->is<ExternalTensorShapeAlongAxisStmt>() &&
                     compares_loaded_index(op, op->lhs)) ||
                    (op->rhs->is<ExternalTensorShapeAlongAxisStmt>() &&
                     compares_loaded_index(op, op->rhs));
      }
    }
    return false;
  });
  // Build the full index only for a possible address or data-dependent check.
  // Container operands (e.g. a nested loop bound) must also veto reuse.
  StmtUseIndex uses;
  for (auto *extent : pending) {
    if (extent->axis > 0 && paths.count(shape_path(*extent))) {
      if (!uses.valid())
        uses.rebuild(root);
      if (feeds_only_indices(extent, uses))
        continue;
    }
    if (has_check && extent->axis == 0 && extent->arg_id.size() == 1) {
      if (!uses.valid())
        uses.rebuild(root);
      const auto &users = uses.users(extent);
      if (!users.empty() && std::all_of(users.begin(), users.end(), [&](Stmt *user) {
            return compares_loaded_index(user, extent);
          })) {
        paths.insert(shape_path(*extent));
        continue;
      }
    }
    exact.insert(shape_path(*extent));
  }
  for (const auto &path : exact)
    paths.erase(path);
  return paths;
}

// Only the outcome of a direct threshold test needs to be fixed. A capacity
// computed from the same axis must continue to read the real descriptor.
// Reject other consumers (in particular loop bounds) for the entire path,
// including separate loads introduced by inlined helpers.
using ExtentCuts = std::map<std::vector<int>, std::set<int>>;

const ConstStmt *extent_cut(const BinaryOpStmt &op) {
  if ((op.op_type != BinaryOpType::cmp_ge && op.op_type != BinaryOpType::cmp_lt) ||
      !op.lhs->is<ExternalTensorShapeAlongAxisStmt>())
    return nullptr;
  auto *limit = op.rhs->cast<ConstStmt>();
  if (!limit || limit->val.dt != PrimitiveType::i32 || limit->val.val_i32 <= 0)
    return nullptr;
  return limit;
}

bool is_extent_test(Stmt *stmt) {
  auto *op = stmt->cast<BinaryOpStmt>();
  return op && extent_cut(*op);
}

ExtentCuts cpu_extent_cuts(Block *root) {
  if (!irpass::analysis::any_statement(root, is_extent_test))
    return {};
  ExtentCuts cuts;
  std::set<std::vector<int>> exact;
  StmtUseIndex uses(root);
  irpass::analysis::gather_statements(root, [&](Stmt *stmt) {
    if (auto *arg = stmt->cast<ArgLoadStmt>(); arg && arg->arg_id.size() > 1) {
      exact.insert(arg->arg_id);
    } else if (auto *extent = stmt->cast<ExternalTensorShapeAlongAxisStmt>()) {
      const auto path = shape_path(*extent);
      for (auto *user : uses.users(extent)) {
        auto *op = user->cast<BinaryOpStmt>();
        if (op && op->lhs == extent) {
          if (auto *cut = extent_cut(*op)) {
            cuts[path].insert(cut->val.val_i32);
            continue;
          }
          auto *divisor = op->rhs->cast<ConstStmt>();
          if (op->op_type == BinaryOpType::floordiv && divisor &&
              divisor->val.dt == PrimitiveType::i32 && divisor->val.val_i32 > 0)
            continue;
        }
        exact.insert(path);
        break;
      }
    }
    return false;
  });
  for (const auto &path : exact)
    cuts.erase(path);
  return cuts;
}

// Recheck after scalar specialization: it can expose new constant comparisons.
// Only fold the thresholds that participated in the original partition.
void bind_extent_tests(Block *root, const ExtentCuts &cuts, const Facts &intervals) {
  auto tests = irpass::analysis::gather_statements(root, is_extent_test);
  for (auto *stmt : tests) {
    auto *op = stmt->as<BinaryOpStmt>();
    const auto path = shape_path(*op->lhs->as<ExternalTensorShapeAlongAxisStmt>());
    auto fixed = intervals.find(path);
    if (fixed == intervals.end() || !cuts.at(path).count(extent_cut(*op)->val.val_i32))
      continue;
    auto *value = op->insert_before_me(std::make_unique<ConstStmt>(TypedConstant(fixed->second)));
    op->replace_operand_with(op->lhs, value);
  }
}

using Dimensions = std::map<std::string, int>;
using TreeDimensions = std::map<int, Dimensions>;

struct StoragePrototype {
  Program &program;
  SNodeTree *tree{nullptr};
  std::vector<SNode *> nodes;

  explicit StoragePrototype(Program &program) : program(program) {}
  ~StoragePrototype() {
    try {
      if (tree)
        program.destroy_snode_tree(tree);
    } catch (...) {
      TI_WARN("Cannot retire unified compile-time storage layout");
    }
  }
};

struct UnifiedLibrary {
  SelectedDirectory directory;
  const aot::GraphMap graphs;
  const bool exact_products;
  std::map<std::string, DenseSNodeSchema> schemas;
  std::vector<std::string> layouts;
  std::map<std::string, std::vector<int>> entry_trees;
  std::map<std::pair<int, Dimensions>, std::weak_ptr<StoragePrototype>> prototypes;

  UnifiedLibrary(std::shared_ptr<const VirtualDir> dir, Arch arch)
      : directory(std::move(dir), arch),
        graphs(aot::load_binary_graph_artifact(directory)),
        exact_products(arch == Arch::cuda &&
                       get_environ_config("TI_AOT_EXPERIMENTAL_EXACT_PRODUCTS") == 1) {
    size_t size;
    if (directory.get_file_size("unified_storage.json", size)) {
      auto catalog = liong::json::parse_complete(read(directory, "unified_storage.json"));
      for (const auto &digest : catalog["trees"].elems()) {
        auto key = string_value(digest);
        if (!schemas.count(key)) {
          auto json = liong::json::print(catalog["schemas"][key]);
          if (LLVM::aot_artifact_sha256(json) != key)
            throw aot::ArtifactLoadError("Changed unified storage schema");
          schemas.emplace(key, DenseSNodeSchema::from_json(json));
        }
        layouts.push_back(std::move(key));
      }
      for (const auto &[name, slots] : catalog["entries"].fields()) {
        if (!directory.entries.count(name))
          throw aot::ArtifactLoadError("Unknown entry in unified storage catalog");
        for (const auto &value : slots.elems()) {
          if (value.ty != liong::json::L_JSON_INT || value.num_int < 0 ||
              size_t(value.num_int) >= layouts.size())
            throw aot::ArtifactLoadError("Invalid unified storage slot");
          entry_trees[name].push_back(int(value.num_int));
        }
      }
    }
  }
  LLVM::ExactProductMode product_mode(const CompileConfig &cfg) const {
    if (!exact_products)
      return LLVM::ExactProductMode::off;
    return cfg.fast_math ? LLVM::ExactProductMode::terminal
                         : LLVM::ExactProductMode::include_ordered_sums;
  }
  std::shared_ptr<StoragePrototype> prototype(Program &program, int slot, const Dimensions &dims) {
    auto key = std::make_pair(slot, dims);
    auto found = prototypes.find(key);
    if (found != prototypes.end()) {
      if (auto cached = found->second.lock())
        return cached;
    }
    std::vector<std::vector<SNode *>> projection;
    auto root = schemas.at(layouts.at(slot)).instantiate_projected(dims, projection);
    auto result = std::make_shared<StoragePrototype>(program);
    for (const auto &member : projection) {
      if (member.size() != 1)
        throw aot::ArtifactLoadError("Ambiguous native SNode member");
      result->nodes.push_back(member.front());
    }
    result->tree = program.add_snode_tree(std::move(root), true);
    for (auto it = prototypes.begin(); it != prototypes.end();) {
      if (it->second.expired())
        it = prototypes.erase(it);
      else
        ++it;
    }
    prototypes.emplace(std::move(key), result);
    return result;
  }
};

class UnifiedModule final : public aot::Module {
 public:
  UnifiedModule(::Runtime &runtime, std::shared_ptr<UnifiedLibrary> library,
                std::unique_ptr<LLVM::KernelLauncher> launcher, gfx::GfxRuntime *graphics,
                LlvmRuntimeExecutor *executor, uint64 *result_buffer, TreeDimensions dimensions = {})
      : runtime_(runtime), library_(std::move(library)), directory_(library_->directory),
        launcher_(std::move(launcher)), graphics_(graphics), executor_(executor),
        result_buffer_(result_buffer), dimensions_(std::move(dimensions)) {
#ifdef TI_WITH_CUDA
    // Runtime-owned physical trees are relocated during registration. Fixed
    // replay must acquire the same physical-tree leases as the native loader.
    if (!library_->layouts.empty() && runtime_.arch == Arch::cuda)
      dynamic_cast<cuda::KernelLauncher &>(*launcher_).enable_sparse_graph_replay();
#endif
  }

  std::unique_ptr<aot::CompiledGraph> get_graph(
      const std::string &name) override {
    return aot::bind_exported_graph(*this, library_->graphs, name);
  }

  std::unique_ptr<UnifiedModule> bind_storage(TreeDimensions dimensions) {
    for (const auto &[slot, values] : dimensions)
      if (slot < 0 || size_t(slot) >= library_->layouts.size())
        throw std::invalid_argument("Unknown unified storage slot");
    return std::make_unique<UnifiedModule>(runtime_, library_,
        executor_ ? make_llvm_aot_launcher(*executor_) : nullptr, graphics_,
        executor_, result_buffer_, std::move(dimensions));
  }
  ~UnifiedModule() override {
    try {
      if (launcher_ && used_) {
        runtime_.wait();
        launcher_->retire_all_kernels();
      }
#ifdef TI_WITH_VULKAN
      if (graphics_ && (!registrations_.empty() || !physical_trees_.empty())) {
        std::vector<gfx::GfxRuntime::KernelHandle> active;
        for (const auto &registration : registrations_)
          if (registration->handle.get_launch_id() >= 0)
            active.push_back(registration->handle);
        graphics_->release_aot_resources(active, physical_trees_);
      }
#endif
      if (executor_ && !physical_trees_.empty()) {
        for (auto &layout : llvm_layouts_)
          executor_->destroy_snode_tree_runtime(layout);
        executor_->release_aot_snode_tree_ids(physical_trees_);
      }
    } catch (const std::exception &e) {
      TI_WARN("Unified AOT kernel retirement failed: {}", e.what());
    } catch (const std::string &e) {
      TI_WARN("Unified AOT kernel retirement failed: {}", e);
    }
  }
  Arch arch() const override { return runtime_.arch; }
  uint64_t version() const override { return 1; }
  size_t get_root_size() const override { return 0; }
  std::vector<size_t> get_root_sizes() const override { return {}; }
  aot::Kernel *specialize_kernel(aot::Kernel &kernel, LaunchContextBuilder &context,
                                 const std::vector<uint32_t> &indices,
                                 const std::vector<uint32_t> &) override {
    const auto &inputs = specialization_reads_.at(kernel.name);
    const auto &reads = inputs.paths;
    // Only read the paths found in the unbound IR. An arbitrary array can
    // have shape and stride slots in its ABI without using them as constants.
    Facts facts;
    auto bind = [&](const std::vector<int> &path) {
      const auto offset = kernel.args_type->get_element_offset(path);
      facts.emplace(path, static_cast<int32_t>(
          aot::read_specialization_constant(kernel, context, offset, 32).value));
    };
    for (uint32_t index : indices) {
      const auto type = aot::specialization_scalar_type(kernel, index);
      if (type != PrimitiveType::i32)
        continue;
      std::vector<int> path{int(index)};
      if (reads.count(path))
        bind(path);
    }
    // A live (unselected) predicate may change between submissions. Only
    // omit a constant when this specialization fixes its branch as dead.
    for (const auto &[slot, guard] : inputs.guards) {
      const auto &[predicate, nonzero] = guard;
      auto value = facts.find({predicate});
      if (value != facts.end() && (value->second != 0) != nonzero)
        facts.erase({slot});
    }
    for (const auto &path : reads) {
      // A root scalar is eligible only when explicitly selected above.
      if (path.size() > 1)
        bind(path);
    }
    const auto grid = first_dispatch_counts_.find(kernel.name);
    bool dynamic_grid = false;
    if (grid != first_dispatch_counts_.end()) {
      auto &counts = grid->second;
      // An immutable Vulkan archive can supply a cached shader without
      // rebuilding source IR. Only ask for the typed proof once a second
      // count would otherwise require a distinct shader.
      auto changed = [&] {
        return std::any_of(counts.begin(), counts.end(), [&](const auto &entry) {
          auto value = facts.find(entry.first);
          return entry.second && value != facts.end() && value->second != *entry.second;
        });
      };
      auto pending = pending_grids_.find(kernel.name);
      if (pending != pending_grids_.end() && changed()) {
        const auto proven = pending->second();
        pending_grids_.erase(pending);
        for (auto it = counts.begin(); it != counts.end();) {
          if (!proven.count(it->first))
            it = counts.erase(it);
          else
            ++it;
        }
      }
      // Keep one fixed grid and one live grid. A separate fixed/live
      // decision per axis makes the number of implementations exponential.
      dynamic_grid = changed();
      for (auto &[path, first] : counts) {
        auto value = facts.find(path);
        if (value == facts.end())
          continue;
        if (!first)
          first = value->second;
        else if (dynamic_grid)
          facts.erase(value);
      }
    }
    const auto &paths = layout_reads_.at(kernel.name);
    const auto descriptors = descriptor_reads_.find(kernel.name);
    if (facts.empty() && paths.empty() && descriptors == descriptor_reads_.end())
      return &kernel;
    if (auto it = extent_cuts_.find(kernel.name); it != extent_cuts_.end()) {
      for (const auto &[path, cuts] : it->second) {
        auto value = facts.find(path);
        if (value == facts.end())
          continue;
        auto upper = cuts.upper_bound(value->second);
        value->second = upper == cuts.begin() ? 0 : *std::prev(upper);
      }
    }
    auto forwarding = forwarded_.find(kernel.name);
    if (forwarding != forwarded_.end() && facts.size() >= 2) {
      for (const auto &[path, proofs] : forwarding->second) {
        if (proofs.empty())
          continue;
        auto scalar = facts.extract(path);
        if (scalar.empty())
          continue;
        auto hit = proofs.find(facts);
        facts.insert(std::move(scalar));
        if (hit != proofs.end())
          return hit->second;
      }
    }
    auto current = specialized_.try_emplace(std::make_pair(kernel.name, facts)).first;
    auto &variants = current->second;
    const bool first = variants.kernels.empty();
    if (first && forwarding != forwarded_.end()) {
      auto peer = current;
      if (current != specialized_.begin() && std::prev(current)->first.first == kernel.name)
        peer = std::prev(current);
      else
        peer = std::next(current);
      if (peer != specialized_.end() && peer->first.first == kernel.name) {
        const auto &known = peer->second;
        auto *candidate = known.kernels.empty() ? nullptr : known.kernels.begin()->second.get();
        if (candidate && prove_unused_scalar(kernel.name, facts, peer->first.second, candidate)) {
          specialized_.erase(current);
          return candidate;
        }
      }
    }
    LayoutWords layout;
#ifdef TI_WITH_VULKAN
    if (first) {
      // Resolve locations against the consumer ABI once, after the generic
      // callable has been created. A failed preparation may be retried.
      variants.words.clear();
      variants.descriptors.clear();
      for (const auto &[path, role] : paths) {
        // A live trailing dimension changes both dense indexing and the
        // corresponding byte strides. Keep that array's pitches live, as
        // on a layout miss. Still key modes, offsets and other arrays.
        if (dynamic_grid && role == LayoutRole::pitch &&
            std::any_of(grid->second.begin(), grid->second.end(), [&](const auto &axis) {
              const auto &shape = axis.first;
              return shape.size() == 3 && shape.front() == path.front() && shape.back() > 0;
            }))
          continue;
        const auto offset = kernel.args_type->get_element_offset(path);
        TI_ERROR_IF(kernel.args_type->get_element_type(path) != PrimitiveType::i32 ||
                        offset < 0 || size_t(offset) + sizeof(uint32_t) > kernel.args_size,
                    "Invalid unified LLVM array layout member");
        variants.words.emplace_back(offset, role);
      }
      if (descriptors != descriptor_reads_.end())
        for (const auto &member : descriptors->second)
          variants.descriptors.emplace_back(kernel.args_type->get_element_offset(member), member);
    }
    const auto *buffer = static_cast<const char *>(context.get_context().arg_buffer);
    for (const auto &[offset, role] : variants.words) {
      uint32_t word;
      std::memcpy(&word, buffer + offset, sizeof(word));
      layout.emplace(offset, word);
    }
    if (!variants.descriptors.empty()) {
      const auto limits = runtime_.get().get_storage_buffer_binding_limits();
      for (const auto &[offset, member] : variants.descriptors)
        layout.emplace(offset, gfx::descriptor_array_byte_bias(
            limits, context.find_resolved_dense_storage_buffer(member)));
    }
#endif
    auto found = variants.kernels.find(layout);
    if (found != variants.kernels.end())
      return found->second.get();
    // Preserve the first fixed layout. On a different layout let the
    // existing JIT address calculation read pitches from the current
    // argument buffer. Keep the addressing mode, descriptor displacement
    // and all numerical facts independent of this choice.
    if (!first && !variants.words.empty()) {
      for (const auto &[offset, role] : variants.words)
        if (role == LayoutRole::pitch)
          layout.erase(offset);
      if (layout.empty() && facts.empty())
        return &kernel;
      auto dynamic = variants.kernels.find(layout);
      if (dynamic != variants.kernels.end())
        return dynamic->second.get();
    }
    std::set<uint32_t> used;
    auto result = compile(kernel.name, facts, layout, first ? &used : nullptr);
    if (first && !layout.empty()) {
      // The existing SPIR-V binding pass reports the union across tasks.
      // Unfolded loads still read the invocation buffer at launch.
      auto &words = variants.words;
      words.erase(std::remove_if(words.begin(), words.end(),
                                 [&](const auto &item) { return !used.count(item.first); }), words.end());
      auto &biases = variants.descriptors;
      biases.erase(std::remove_if(biases.begin(), biases.end(),
                                  [&](const auto &item) { return !used.count(item.first); }), biases.end());
      for (auto it = layout.begin(); it != layout.end();)
        it = used.count(it->first) ? std::next(it) : layout.erase(it);
    }
    static_cast<CallableBase &>(*result) = static_cast<const CallableBase &>(kernel);
    return variants.kernels.emplace(std::move(layout), std::move(result)).first->second.get();
  }
 protected:
  const VirtualDir *data_source() const override { return &directory_; }
  std::unique_ptr<aot::Kernel> make_new_kernel(const std::string &name) override {
    return directory_.entries.count(name) ? compile(name, {}) : nullptr;
  }
  std::unique_ptr<aot::KernelTemplate> make_new_kernel_template(const std::string &) override {
    throw std::invalid_argument("Unified library requires a typed entry");
  }
  std::unique_ptr<aot::Field> make_new_field(const std::string &) override {
    throw std::invalid_argument("Unified library has no named native storage here");
  }
 private:
  // Probe one nearby successful specialization only on a CPU miss. Remove
  // the changed scalar from both bindings: if the other fixed facts remove
  // every use, the existing implementation is valid for any scalar value.
  bool prove_unused_scalar(const std::string &name, const Facts &facts,
                           const Facts &previous, aot::Kernel *candidate) {
    if (facts.size() < 2 || facts.size() != previous.size())
      return false;
    auto changed = facts.end();
    for (auto it = facts.begin(), other = previous.begin(); it != facts.end(); ++it, ++other) {
      if (it->first != other->first)
        return false;  // Different sets of live inputs or descriptor axes.
      if (it->second != other->second) {
        if (changed != facts.end() || it->first.size() != 1)
          return false;
        changed = it;
      }
    }
    if (changed == facts.end())
      return false;
    auto &scalars = forwarded_.at(name);
    auto scalar = scalars.find(changed->first);
    if (scalar == scalars.end())
      return false;
    TI_COMPILE_PROFILER("cpp.unified.prepare.check_forwarded_scalar");
    auto common = facts;
    common.erase(changed->first);
    auto &program = runtime_.get_unified_compiler();
    bool needs_device = false;
    auto entry = LLVM::read_bound_unified_kernel(
        program, name, directory_.root_unit(directory_.entries.at(name)),
        *directory_.signature(name), common, runtime_.get().get_caps(),
        [this](const std::string &hash) { return directory_.unit(hash); },
        {}, {}, &needs_device, directory_.identity(name), directory_.bindings(name),
        LLVM::ExactProductMode::off);  // CPU-only proof, as for the compiled variant.
    if (needs_device)
      return false;
    // Dead frame stores can leave an unused argument declaration. Inspect
    // operands, including container operands, rather than counting loads.
    StmtUseIndex uses(entry->ir.get());
    const bool used = irpass::analysis::any_statement(entry->ir.get(), [&](Stmt *stmt) {
      auto *arg = stmt->cast<ArgLoadStmt>();
      return arg && arg->arg_id == changed->first && !uses.users(arg).empty();
    });
    if (used)
      return false;
    scalar->second.emplace(std::move(common), candidate);
    return true;
  }

  // Materialize only the storage connected to this entry. Trees used by one
  // shader share a diagnostic domain, even when other entries use a subset.
  std::vector<std::vector<SNode *>> storage(const std::string &name) {
    const auto found = library_->entry_trees.find(name);
    if (found == library_->entry_trees.end())
      return {};
    const auto &slots = found->second;
    if (!slots.empty() && !nodes_.count(slots.front())) {
      std::set<int> needed(slots.begin(), slots.end());
      size_t old_size;
      do {
        old_size = needed.size();
        for (const auto &[entry, connected] : library_->entry_trees)
          if (std::any_of(connected.begin(), connected.end(), [&](int i) { return needed.count(i); }))
            needed.insert(connected.begin(), connected.end());
      } while (needed.size() != old_size);
      prepare_trees(needed);
    }
    std::vector<std::vector<SNode *>> result;
    for (int slot : slots)
      result.push_back(nodes_.at(slot));
    return result;
  }

  void prepare_trees(const std::set<int> &slots) {
    auto &program = runtime_.get_unified_compiler();
    std::map<int, std::vector<SNode *>> nodes;
    std::map<int, int> bindings;
    std::vector<std::shared_ptr<StoragePrototype>> prototypes;
    std::vector<int> logical;
    for (int slot : slots) {
      auto layout = library_->prototype(program, slot, dimensions_[slot]);
      logical.push_back(layout->tree->id());
      bindings.emplace(layout->tree->id(), -1);
      nodes.emplace(slot, layout->nodes);
      prototypes.push_back(std::move(layout));
    }
    compile_trees_.reserve(compile_trees_.size() + slots.size());
    physical_trees_.reserve(physical_trees_.size() + slots.size());
    std::vector<int> physical;
    if (executor_) {
      auto &compiler = dynamic_cast<LlvmProgramImpl &>(*program.get_program_impl());
      std::vector<LLVM::SNodeTreeLayout> layouts;
      for (int id : logical)
        layouts.push_back(compiler.get_cached_field(id));
      llvm_layouts_.reserve(llvm_layouts_.size() + layouts.size());
      physical = executor_->reserve_aot_snode_tree_ids(logical.size());
      size_t initialized = 0;
      try {
        for (auto &layout : layouts) {
          layout.tree_id = physical[initialized];
          executor_->initialize_llvm_runtime_snodes(layout, result_buffer_);
          ++initialized;
        }
      } catch (...) {
        while (initialized)
          executor_->destroy_snode_tree_runtime(layouts[--initialized]);
        executor_->release_aot_snode_tree_ids(physical);
        throw;
      }
      std::move(layouts.begin(), layouts.end(), std::back_inserter(llvm_layouts_));
    }
#ifdef TI_WITH_VULKAN
    else {
      std::map<int, int> domains = bindings;
      std::vector<gfx::AotSNodeTreeResources> recipes;
      for (int id : logical)
        recipes.push_back(program.gfx_aot_tree_resources(id));
      std::vector<gfx::SNodeTreeResourceSource> sources;
      for (const auto &recipe : recipes)
        sources.push_back({recipe.producer_tree_id, &recipe.resources});
      physical = graphics_->allocate_aot_snode_trees(sources);
      for (auto &[id, domain] : domains)
        domain = physical.front();
      diagnostic_domains_.merge(domains);
    }
#endif
    for (size_t i = 0; i < logical.size(); ++i)
      bindings.at(logical[i]) = physical[i];
    tree_bindings_.merge(bindings);
    physical_trees_.insert(physical_trees_.end(), physical.begin(), physical.end());
    std::move(prototypes.begin(), prototypes.end(), std::back_inserter(compile_trees_));
    nodes_.merge(nodes);
  }

  std::string deployment_target() const {
#ifdef TI_WITH_CUDA
    if (arch() == Arch::cuda) {
      auto &device = CUDAContext::get_instance();
      return fmt::format(
          "forge-unified-cuda-v2/{}/{}/{}/{}/{}/{}/{}/",
          taichi::get_version_string(), taichi::get_commit_hash(),
          taichi::get_forge_native_abi_revision(),
          taichi::get_forge_native_compiler_abi(), LLVM_VERSION_STRING,
          device.get_mcpu(), device.get_mattrs());
    }
#endif
    if (!arch_is_cpu(arch()))
      return {};
    static const auto host_target = [] {
      auto host = llvm::orc::JITTargetMachineBuilder::detectHost();
      if (!host) {
        llvm::consumeError(host.takeError());
        return std::string{};
      }
      return fmt::format(
          "forge-unified-cpu-v3/{}/{}/{}/{}/{}/{}/{}/{}/",
          taichi::get_version_string(), taichi::get_commit_hash(),
          taichi::get_forge_native_abi_revision(),
          taichi::get_forge_native_compiler_abi(), LLVM_VERSION_STRING,
          host->getTargetTriple().str(), host->getCPU(),
          host->getFeatures().getString());
    }();
    return host_target;
  }

  bool reusable_llvm(const CompileConfig &cfg) const {
    // Experimental product lowering changes the materialized IR. Leave its
    // source reconstruction and validation on the ordinary path.
    return arch_is_cpu(arch()) ||
           (arch() == Arch::cuda && !library_->exact_products &&
            cfg.offline_cache && !cfg.debug && runtime_.owns_unified_compiler());
  }

  std::shared_ptr<KernelExecutionHandle> compile_entry(
      Program &program,
      const CompileConfig &cfg,
      const DeviceCapabilityConfig &caps,
      Kernel &kernel,
      bool reusable,
      std::function<std::unique_ptr<Kernel>()> restore) {
    if (reusable && cfg.offline_cache && !cfg.debug &&
        runtime_.owns_unified_compiler()) {
      // The reader names a kernel by its verified closure, ABI and substituted
      // facts. The compilation manager adds config, capabilities and schema.
      // Never persist resource owners, launch handles or instance bindings.
      const auto target = deployment_target();
      if (target.empty())
        return program.compile_kernel_execution_handle(cfg, caps, kernel, restore);
      kernel.set_persistent_ir_identity(target + kernel.get_name());
      if (restore) {
        restore = [read = std::move(restore), target] {
          auto full = read();
          full->set_persistent_ir_identity(target + full->get_name());
          return full;
        };
      }
    }
    return program.compile_kernel_execution_handle(cfg, caps, kernel, restore);
  }

  std::shared_ptr<KernelExecutionHandle> materialize(const std::string &name,
                                                     const CompileConfig &cfg) {
    auto &program = runtime_.get_unified_compiler();
    auto signature = directory_.signature(name);
    const auto &caps = runtime_.get().get_caps();
    const auto trees = storage(name);
    const auto &absent = directory_.absent_inputs(name);
    auto read_source = [&] {
      return LLVM::read_bound_unified_kernel(program, name, directory_.root_unit(directory_.entries.at(name)),
          *signature, {}, caps, [this](const std::string &hash) { return directory_.unit(hash); },
          trees, absent, nullptr, directory_.identity(name),
          directory_.bindings(name), library_->product_mode(cfg));
    };
    // Direct calls use the verified generic interface as well. A different
    // cache key retains its dynamic arguments instead of a bound fact set.
    if (trees.empty() && directory_.is_immutable() && absent.empty() && !cfg.print_ir &&
        (reusable_llvm(cfg) || (arch() == Arch::vulkan && cfg.offline_cache))) {
      auto kernel = LLVM::declare_unified_kernel(program, name, directory_.identity(name),
                                                 *signature, {}, caps, trees);
      return compile_entry(program, cfg, caps, *kernel, reusable_llvm(cfg), read_source);
    }
    auto kernel = read_source();
    return program.compile_kernel_execution_handle(cfg, caps, *kernel);
  }

  KernelLaunchHandle register_llvm(const KernelExecutionHandle &execution) {
    const auto &data = dynamic_cast<const LLVM::CompiledKernelData &>(execution.compiled());
    KernelRegistrationState registration;
    KernelLaunchHandle handle;
    if (data.has_snode_tree_dependencies()) {
      LLVM::CompiledKernelData::InternalData rebound(data.get_internal_data());
      LLVM::resolve_aot_tree_ids(*rebound.compiled_data.module, tree_bindings_);
      for (int &id : rebound.used_snode_tree_ids)
        id = tree_bindings_.at(id);
      std::sort(rebound.used_snode_tree_ids.begin(), rebound.used_snode_tree_ids.end());
      LLVM::CompiledKernelData relocated(arch(), std::move(rebound));
      handle = launcher_->register_llvm_kernel(relocated, registration);
    } else {
      handle = launcher_->register_llvm_kernel(data, registration);
    }
    used_ = true;
    return handle;
  }

#ifdef TI_WITH_VULKAN
  gfx::GfxRuntime::RegisterParams gfx_params(const KernelExecutionHandle &execution,
                                             const std::string &name) {
    const auto &data = dynamic_cast<const spirv::CompiledKernelData &>(execution.compiled()).get_internal_data();
    gfx::GfxRuntime::RegisterParams params;
    params.kernel_attribs = data.metadata.kernel_attribs;
    params.kernel_attribs.name = name;
    // A bound width baked into LocalSize no longer passes through
    // bound_pipeline(). Admit its launch and shared storage on this device.
    const auto &limits = static_cast<vulkan::VulkanDevice &>(runtime_.get())
                             .get_vk_physical_device_props().limits;
    for (const auto &task : params.kernel_attribs.tasks_attribs) {
      if (task.has_model_workgroup())
        continue;
      const uint32_t width = task.advisory_num_threads_per_group;
      TI_ERROR_IF(width > limits.maxComputeWorkGroupSize[0] ||
                      width > limits.maxComputeWorkGroupInvocations,
                  "Workgroup size {} exceeds the Vulkan device limit", width);
      TI_ERROR_IF(uint64_t(task.static_shared_array_bytes) > limits.maxComputeSharedMemorySize,
                  "Static workgroup storage exceeds the Vulkan device limit");
    }
    params.task_spirv_source_codes = data.src.spirv_src;
    params.num_snode_trees = data.metadata.num_snode_trees;
    params.snode_tree_ids = data.metadata.used_snode_tree_ids;
    if (!params.snode_tree_ids.empty()) {
      params.root_buffer_bindings.resize(params.num_snode_trees, -1);
      params.sparse_diagnostic_domain = diagnostic_domains_.at(params.snode_tree_ids.front());
      for (int &id : params.snode_tree_ids) {
        params.root_buffer_bindings.at(id) = tree_bindings_.at(id);
        id = tree_bindings_.at(id);
      }
    }
    return params;
  }
#endif

  std::unique_ptr<aot::Kernel> deferred(const std::string &name, Kernel &kernel,
                                        const CompileConfig &cfg, ArrayPaths proven) {
    const auto &caps = runtime_.get().get_caps();
    auto read_generic = [this, name, products = library_->product_mode(cfg)](bool &needs_binding) {
      auto &program = runtime_.get_unified_compiler();
      const auto &target_caps = runtime_.get().get_caps();
      const auto signature = directory_.signature(name);
      return LLVM::read_bound_unified_kernel(program, name, directory_.root_unit(directory_.entries.at(name)),
          *signature, {}, target_caps, [this](const std::string &digest) { return directory_.unit(digest); },
          storage(name), directory_.absent_inputs(name), &needs_binding, directory_.identity(name),
          directory_.bindings(name), products);
    };
    if (arch() == Arch::vulkan && first_dispatch_counts_.count(name)) {
      pending_grids_[name] = [read_generic, cfg] {
        bool needs_binding = false;
        auto source = read_generic(needs_binding);
        if (needs_binding)
          return RuntimePaths{};
        const auto extents = parallel_dispatch_extents(*source, cfg);
        return collect_runtime_paths(source->ir->as<Block>(), extents, true, [](Stmt *) {});
      };
    }
    auto load_layouts = [this, read_generic, cfg] {
      bool needs_binding = false;
      auto generic = read_generic(needs_binding);
      return runtime_.get_unified_compiler().unified_kernel_affine_arguments(
          cfg, runtime_.get().get_caps(), *generic);
    };
    if (launcher_) {
      LLVM::KernelCallContract abi;
      abi.args.assign(kernel.nested_parameters.begin(), kernel.nested_parameters.end());
      abi.rets = kernel.rets;
      abi.ret_type = kernel.ret_type;
      abi.ret_size = kernel.ret_size;
      abi.args_type = kernel.args_type;
      abi.args_size = kernel.args_size;
      return std::make_unique<DeferredLayoutKernel<llvm_aot::KernelImpl>>(
          std::move(proven), std::move(load_layouts), launcher_.get(), KernelLaunchHandle{}, arch(), name, abi, ArrayPaths{},
          [this, name, cfg] { return register_llvm(*materialize(name, cfg)); });
    }
#ifdef TI_WITH_VULKAN
    gfx::GfxRuntime::RegisterParams binding;
    binding.kernel_attribs.name = name;
    binding.kernel_attribs.ctx_attribs = spirv::KernelContextAttributes(kernel, &caps);
    auto registration = std::make_shared<gfx::AotKernelRegistration>();
    registration->load_code = [this, name, cfg, slot = registration.get()] {
      auto params = gfx_params(*materialize(name, cfg), name);
      slot->compiled_params = std::make_unique<gfx::GfxRuntime::RegisterParams>(std::move(params));
    };
    registrations_.push_back(registration);
    return std::make_unique<DeferredLayoutKernel<gfx::KernelImpl>>(std::move(proven), std::move(load_layouts),
                                             graphics_, std::move(binding), nullptr,
                                             std::vector<uint32_t>{}, std::move(registration));
#else
    throw std::invalid_argument("Unified Vulkan prepare requires Vulkan support");
#endif
  }

  std::unique_ptr<aot::Kernel> compile(const std::string &name, const Facts &facts,
                                       const LayoutWords &layout = {},
                                       std::set<uint32_t> *layout_offsets = nullptr) {
    TI_COMPILE_PROFILER("cpp.unified.prepare.compile");
    auto &program = runtime_.get_unified_compiler();
    auto signature = directory_.signature(name);
    const auto &options = signature->description;
    CompileConfig cfg = program.compile_config();
    cfg.fast_math = bool(options["fast_math"]);
    cfg.debug = bool(options["debug"]);
    // This is target materialization for an AOT module. Use the same compact
    // descriptor addressing and private-value lowering as its native shader
    // producer. Target selection still belongs to the consumer's live device.
    cfg.spirv_omit_value_names = arch() == Arch::vulkan;
    cfg.advanced_optimization = bool(options["advanced_optimization"]);
    cfg.llvm_opt_level = int(options["llvm_opt_level"]);
    cfg.external_optimization_level = int(options["external_optimization_level"]);
    // Older signatures precede per-entry target compilation budgets.
    if (options.obj.inner.count("compile_tier"))
      cfg.compile_tier = string_value(options["compile_tier"]);
    if (options.obj.inner.count("full_simplify_global_iter_cap")) {
      cfg.full_simplify_global_iter_cap = int(options["full_simplify_global_iter_cap"]);
      // Produce already resolved the cap. A full-tier cap of one can be explicit.
      cfg.set_option_source(CompileOption::full_simplify_global_iter_cap,
                            CompileOptionSource::export_override);
    }
    const auto &caps = runtime_.get().get_caps();
    bool needs_bound_device = false;
    const bool unbound = facts.empty() && layout.empty();
    const auto &digest = directory_.entries.at(name);
    const auto &absent = directory_.absent_inputs(name);
    const auto trees = storage(name);
    cfg.llvm_aot_relocatable_roots = !trees.empty();
    std::string bitcode;
    auto root = [&]() -> const std::string & {
      if (bitcode.empty())
        bitcode = directory_.root_unit(digest);
      return bitcode;
    };
    auto identity = directory_.identity(name);
    const auto cuts = extent_cuts_.find(name);
    Facts exact, intervals;
    if (!unbound && cuts != extent_cuts_.end()) {
      // The interval determines the tests, never the descriptor value.
      // Separate this code identity from both unbound and exact shapes.
      exact = facts;
      for (const auto &item : cuts->second) {
        if (auto value = exact.extract(item.first); !value.empty()) {
          identity += fmt::format("|extent[{}]={}", fmt::join(item.first, ","), value.mapped());
          intervals.insert(std::move(value));
        }
      }
    }
    // The cached declaration and the materialized body must use the
    // same interval identity and the same remaining exact facts.
    const auto &bound_facts = intervals.empty() ? facts : exact;
    auto read_source = [&] {
      auto entry = LLVM::read_bound_unified_kernel(program, name, root(),
          *signature, bound_facts, caps,
          [this](const std::string &hash) { return directory_.unit(hash); }, trees,
          absent, unbound ? &needs_bound_device : nullptr, identity,
          directory_.bindings(name), library_->product_mode(cfg));
      if (!intervals.empty())
        bind_extent_tests(entry->ir->as<Block>(), cuts->second, intervals);
      return entry;
    };
    const bool inspectable = directory_.is_immutable() && absent.empty() && !cfg.print_ir;
    const bool immutable_vulkan = arch() == Arch::vulkan && inspectable;
    std::function<std::unique_ptr<Kernel>()> restore_source;
    // Lookup already verified the immutable closure for this module. Probe
    // the compiler's code key (including selected helpers, ABI and
    // bound facts) before expanding it again. Storage and unavailable inputs
    // still require instance-specific validation. Launch state stays local.
    const bool reusable = inspectable && trees.empty() && reusable_llvm(cfg);
    if (!unbound && (reusable || (immutable_vulkan && cfg.offline_cache)))
      restore_source = read_source;
    auto declare = [&] {
      return LLVM::declare_unified_kernel(program, name, identity, *signature, bound_facts, caps, trees);
    };
    std::unique_ptr<Kernel> kernel;
    if (unbound) {
      auto &inputs = specialization_reads_[name];
      auto &reads = inputs.paths;
      auto &layout_reads = layout_reads_[name];
      const bool descriptor_offsets = arch() == Arch::vulkan &&
          !caps.get(DeviceCapability::spirv_has_physical_storage_buffer);
      auto note_descriptor = [&](const std::vector<int> &path, bool gradient) {
        if (!descriptor_offsets)
          return;
        // The launch context resolves this displacement inside the aligned
        // binding. The allocation address itself is never a code fact.
        auto member = path;
        member.push_back(gradient ? TypeFactory::GRAD_PTR_POS_IN_NDARRAY :
                                    TypeFactory::DATA_PTR_POS_IN_NDARRAY);
        descriptor_reads_[name].insert(std::move(member));
      };
      // Reverse AD introduces gradient accesses after portable analysis.
      // Include their independent offsets for descriptor-backed Vulkan.
      auto note_gradients = [&](const Kernel &entry) {
        if (descriptor_offsets && entry.autodiff_mode == AutodiffMode::kReverse)
          for (const auto &[path, param] : entry.nested_parameters)
            if (param.ptype == ParameterType::kNdarray && param.needs_grad)
              note_descriptor(path, true);
      };
      auto note_layout = [&](const std::vector<int> &id, int rank, bool affine) {
        if (rank <= 0)
          return;
        auto path = id;
        path.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
        path.push_back(0);
        for (int axis = 1; axis < rank; ++axis) {
          path.back() = axis;
          layout_reads.emplace(path, LayoutRole::pitch);
        }
        if (affine) {
          path.back() = TypeFactory::affine_mode_pos_in_ndarray(rank);
          layout_reads.emplace(path, LayoutRole::addressing_mode);
          for (int axis = 0; axis < rank; ++axis) {
            path.back() = TypeFactory::stride_pos_in_ndarray(rank, axis);
            layout_reads.emplace(path, LayoutRole::pitch);
          }
        }
      };
      // A verified immutable closure can describe an unbound call without
      // building the full numerical IR. Materialize only on a target miss.
      if (inspectable && trees.empty()) {
        LLVM::UnifiedArgumentReads ports;
        // LLVM leaf kernels have no helper expansion to avoid. The string
        // table is only a cost hint; the reader verifies all actual calls.
        if ((immutable_vulkan || root().find("forge.fn.") != std::string::npos) &&
            LLVM::inspect_unified_arguments(name, root(), arch(), caps,
                [this](const std::string &hash) { return directory_.unit(hash); },
                directory_.bindings(name), ports)) {
          auto declaration = declare();
          note_gradients(*declaration);
          ArrayPaths proven;
          for (const auto &[slot, guard] : ports.scalars) {
            reads.insert({slot});
            if (guard)
              inputs.guards.emplace(slot, *guard);
          }
          if (arch_is_cpu(arch()) && !cfg.debug &&
              declaration->autodiff_mode == AutodiffMode::kNone &&
              !ports.forwarded_scalars.empty()) {
            auto &hints = forwarded_[name];
            for (int slot : ports.forwarded_scalars)
              hints.try_emplace(std::vector<int>{slot});
          }
          for (const auto &[slot, array] : ports.arrays) {
            const auto it = declaration->nested_parameters.find({slot});
            TI_ERROR_IF(it == declaration->nested_parameters.end(),
                        "Invalid unified array argument");
            if (it->second.ptype != ParameterType::kNdarray)
              continue;
            const int rank = it->second.total_dim - it->second.element_shape.size();
            for (int axis : array.axes) {
              TI_ERROR_IF(axis < 0 || axis >= rank, "Invalid unified array axis");
              std::vector<int> path{slot, TypeFactory::SHAPE_POS_IN_NDARRAY, axis};
              reads.insert(path);
              // Only Vulkan has a deferred dispatch proof. Keep helper
              // inputs exact, including an axis also read by the caller.
              if (immutable_vulkan && !cfg.debug && ports.prove_strides &&
                  !array.helper_axes.count(axis))
                first_dispatch_counts_[name].try_emplace(path);
            }
            bool supported = ports.prove_strides;
            for (const auto &[ndim, grad, affine] : array.addresses) {
              TI_ERROR_IF(ndim != rank, "Invalid unified array rank");
              note_descriptor({slot}, grad);
              if (arch() == Arch::vulkan)
                note_layout({slot}, ndim, affine);
              supported &= affine;
            }
            if (supported)
              proven.push_back({slot});
          }
          return deferred(name, *declaration, cfg, std::move(proven));
        }
      }

      kernel = read_source();
      note_gradients(*kernel);
      std::set<Stmt *> dispatch_extents;
      if (!needs_bound_device && absent.empty()) {
        if (arch_is_cpu(arch()) || arch() == Arch::cuda || arch() == Arch::vulkan)
          dispatch_extents = parallel_dispatch_extents(*kernel, cfg);
        if (arch_is_cpu(arch()))
          dispatch_extents.merge(cpu_dispatch_extents(kernel->ir->as<Block>()));
      }
      ForwardedScalars forwarded;
      auto observe = [&](Stmt *stmt) {
        if (auto *store = stmt->cast<LocalStoreStmt>(); store && arch_is_cpu(arch())) {
          auto *arg = store->val->cast<ArgLoadStmt>();
          if (arg && !arg->is_ptr && arg->arg_id.size() == 1 && arg->ret_type == PrimitiveType::i32)
            forwarded.try_emplace(arg->arg_id);
        } else if (auto *arg = stmt->cast<ArgLoadStmt>()) {
          if (!arg->is_ptr && arg->ret_type == PrimitiveType::i32)
            reads.insert(arg->arg_id);
        } else if (auto *extent = stmt->cast<ExternalTensorShapeAlongAxisStmt>()) {
          reads.insert(shape_path(*extent));
        } else if (auto *ptr = stmt->cast<ExternalPtrStmt>(); ptr && arch() == Arch::vulkan) {
          // Array addressing introduces descriptor loads in target codegen,
          // after the portable IR's explicit argument loads were specialized.
          auto *base = ptr->base_ptr->cast<ArgLoadStmt>();
          if (base) {
            note_descriptor(base->arg_id, ptr->is_grad);
            note_layout(base->arg_id, ptr->ndim, ptr->runtime_affine && ptr->byte_stride == 0);
          }
        } else if (auto *base = stmt->cast<ExternalTensorBasePtrStmt>()) {
          note_descriptor(base->arg_id, base->is_grad);
        }
      };
      const auto runtime_paths = collect_runtime_paths(
          kernel->ir->as<Block>(), dispatch_extents,
          !cfg.debug && !needs_bound_device && absent.empty(), observe);
      // Texture extents and descriptor metadata are not ndarray shape facts.
      for (auto it = reads.begin(); it != reads.end();) {
        const auto &path = *it;
        if (path.size() == 1) {
          ++it;
          continue;
        }
        if (path.size() >= 3 && path[path.size() - 2] == TypeFactory::SHAPE_POS_IN_NDARRAY) {
          const auto origin = kernel->nested_parameters.find(
              std::vector<int>(path.begin(), path.end() - 2));
          if (origin != kernel->nested_parameters.end() &&
              origin->second.ptype == ParameterType::kNdarray &&
              unsigned(path.back()) < origin->second.total_dim - origin->second.element_shape.size()) {
            ++it;
            continue;
          }
        }
        it = reads.erase(it);
      }
      if (arch_is_cpu(arch()) && !needs_bound_device && absent.empty() &&
          kernel->autodiff_mode == AutodiffMode::kNone && !reads.empty()) {
        auto cuts = cpu_extent_cuts(kernel->ir->as<Block>());
        if (!cuts.empty())
          extent_cuts_[name] = std::move(cuts);
        else
          extent_cuts_.erase(name);
      }
      if (arch_is_cpu(arch()) && directory_.is_immutable() && !cfg.debug &&
          !needs_bound_device && absent.empty() && trees.empty() &&
          kernel->autodiff_mode == AutodiffMode::kNone && !extent_cuts_.count(name) &&
          !forwarded.empty())
        forwarded_.emplace(name, std::move(forwarded));
      // Preserve lazy materialization even when all shape reads are
      // launch inputs or compared against live data.
      const bool defer = needs_bound_device || !reads.empty() ||
                         !layout_reads.empty() || descriptor_reads_.count(name);
      for (const auto &path : runtime_paths) {
        if (!arch_is_cpu(arch()))
          reads.erase(path);
        else
          first_dispatch_counts_[name].try_emplace(path);
      }
      if (defer)
        return deferred(name, *kernel, cfg,
                        irpass::analysis::gather_kernel_runtime_dependencies(*kernel->ir).runtime_affine_arrays);
    } else {
      kernel = restore_source ? declare() : read_source();
    }
    auto execution = compile_entry(program, cfg, caps, *kernel, reusable,
                                   std::move(restore_source));
    if (launcher_) {
      auto &data = dynamic_cast<const LLVM::CompiledKernelData &>(execution->compiled());
      const auto &abi = data.get_internal_data();
      return std::make_unique<llvm_aot::KernelImpl>(launcher_.get(), KernelLaunchHandle{}, arch(),
          name, abi, LLVM::runtime_affine_arrays(*abi.compiled_data.module),
          [this, execution] { return register_llvm(*execution); });
    }
#ifdef TI_WITH_VULKAN
    auto params = gfx_params(*execution, name);
    if (!layout.empty()) {
      TI_COMPILE_PROFILER("cpp.unified.prepare.specialize_shader_layout");
      std::vector<vulkan::ShaderArgumentConstant> values;
      for (const auto &[offset, word] : layout)
        values.push_back({offset, 32, word});
      const auto folded = gfx::specialize_task_arguments(params, values, std::max(1, cfg.num_compile_threads),
                                                         /*layout_words_only=*/true, layout_offsets);
      TI_DEBUG("Unified Vulkan specialization {} folded {} ABI loads for {} layout words",
               name, folded, values.size());
    }
    auto registration = std::make_shared<gfx::AotKernelRegistration>();
    registrations_.push_back(registration);
    return std::make_unique<gfx::KernelImpl>(graphics_, std::move(params), nullptr,
                                             std::vector<uint32_t>{}, std::move(registration));
#else
    throw std::invalid_argument("Unified Vulkan prepare requires Vulkan support");
#endif
  }
  ::Runtime &runtime_;
  std::shared_ptr<UnifiedLibrary> library_;
  const SelectedDirectory &directory_;
  std::unique_ptr<LLVM::KernelLauncher> launcher_;
  gfx::GfxRuntime *graphics_;
  LlvmRuntimeExecutor *executor_;
  uint64 *result_buffer_;
  TreeDimensions dimensions_;
  std::map<int, std::vector<SNode *>> nodes_;
  std::vector<std::shared_ptr<StoragePrototype>> compile_trees_;
  std::map<int, int> tree_bindings_;
  std::vector<int> physical_trees_;
  std::vector<LLVM::SNodeTreeLayout> llvm_layouts_;
  std::atomic<bool> used_{false};
  std::map<std::string, SpecializationReads> specialization_reads_;
  std::map<std::string, ForwardedScalars> forwarded_;
  std::map<std::string, ExtentCuts> extent_cuts_;
  std::map<std::string, std::function<RuntimePaths()>> pending_grids_;
  std::map<std::string, std::map<std::vector<int>, std::optional<int>>> first_dispatch_counts_;
  std::map<std::string, LayoutReads> layout_reads_;
  std::map<std::string, std::set<std::vector<int>>> descriptor_reads_;
  std::map<std::pair<std::string, Facts>, LayoutVariants> specialized_;
#ifdef TI_WITH_VULKAN
  std::map<int, int> diagnostic_domains_;
  std::vector<std::shared_ptr<gfx::AotKernelRegistration>> registrations_;
#endif
};
}

bool is_unified_library(const VirtualDir &dir) {
  size_t ignored;
  return dir.get_file_size("unified_llvm.json", ignored);
}

std::unique_ptr<aot::Module> load_unified_library(
    ::Runtime &runtime, std::shared_ptr<const VirtualDir> source,
    std::unique_ptr<LLVM::KernelLauncher> launcher, gfx::GfxRuntime *graphics,
    LlvmRuntimeExecutor *executor, uint64 *result_buffer) {
  return std::make_unique<UnifiedModule>(runtime, std::make_shared<UnifiedLibrary>(std::move(source), runtime.arch),
                                         std::move(launcher), graphics, executor, result_buffer);
}
}  // namespace capi

TiAotModule ti_bind_unified_snode_module_ext(TiRuntime runtime, TiAotModule module,
                                             uint64_t description_size, const char *description) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(module);
  TI_CAPI_ARGUMENT_NULL_RV(description);
  auto &rt = *reinterpret_cast<Runtime *>(runtime);
  std::lock_guard<std::recursive_mutex> lock(rt.submission_mutex());
  auto *owner = reinterpret_cast<AotModule *>(module);
  if (!rt.owns_module(owner))
    throw MemoryBindingError("Storage instance requires a live module in this runtime");
  auto *unified = dynamic_cast<capi::UnifiedModule *>(&owner->get());
  auto specification = liong::json::parse_complete(std::string(description, description_size));
  if (!unified) {
#ifdef TI_WITH_VULKAN
    if (rt.arch == taichi::Arch::vulkan && specification.is_arr()) {
      std::vector<std::string> accessors;
      std::map<std::string, std::vector<uint32_t>> shapes;
      for (const auto &item : specification.elems()) {
        if (item.is_str()) {
          accessors.push_back(static_cast<const std::string &>(item));
          continue;
        }
        if (!item.is_obj() || item.obj.inner.size() != 2 ||
            !item.obj.inner.count("accessor") || !item.obj.inner.count("shape") ||
            !item["accessor"].is_str() || !item["shape"].is_arr())
          throw MemoryBindingError("Expected a sparse field accessor and Vulkan grid shape");
        accessors.push_back(static_cast<const std::string &>(item["accessor"]));
        auto &axes = shapes[accessors.back()];
        for (const auto &axis : item["shape"].elems()) {
          if (axis.is_null()) {
            axes.push_back(0);
          } else if (axis.ty == liong::json::L_JSON_INT &&
                     axis.num_int > 0 && axis.num_int <= INT32_MAX) {
            axes.push_back(static_cast<uint32_t>(axis.num_int));
          } else {
            throw MemoryBindingError("Vulkan sparse grid axis must be a positive integer");
          }
        }
      }
      auto view = taichi::lang::gfx::bind_aot_snode_module(owner->retain_code(), accessors, shapes);
      return reinterpret_cast<TiAotModule>(new AotModule(rt, std::move(view)));
    }
#endif
    throw MemoryBindingError("Storage specialization requires a unified module");
  }
  capi::TreeDimensions dimensions;
  for (const auto &[key, axes] : specification.fields()) {
    size_t end;
    int slot = std::stoi(key, &end);
    if (end != key.size() || !dimensions.emplace(slot, capi::Dimensions{}).second)
      throw MemoryBindingError("Invalid unified storage slot");
    for (const auto &[axis, value] : axes.fields()) {
      if (value.ty != liong::json::L_JSON_INT || value.num_int <= 0 ||
          value.num_int > std::numeric_limits<int>::max())
        throw MemoryBindingError("Storage dimensions require positive i32 integers");
      dimensions.at(slot).emplace(axis, int(value.num_int));
    }
  }
  return reinterpret_cast<TiAotModule>(new AotModule(rt, unified->bind_storage(std::move(dimensions))));
  TI_CAPI_TRY_CATCH_END();
  return TI_NULL_HANDLE;
}
