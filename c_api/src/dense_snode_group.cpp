#include "taichi_core_impl.h"
#include <cstring>
#include <limits>
#include <set>
#include <tuple>

#include "argument_binding.h"
#ifdef TI_WITH_LLVM
#include "taichi_llvm_impl.h"
#include "taichi/codegen/llvm/struct_llvm.h"
#include "taichi/runtime/llvm/llvm_runtime_executor.h"
#endif
#include "taichi/struct/dense_snode_schema.h"

namespace {
using namespace taichi::lang;

#ifdef TI_WITH_LLVM
struct GroupAllocation {
  DeviceAllocation allocation{};
  LlvmRuntimeExecutor *executor{nullptr};
  ~GroupAllocation() {
    // A backend failure must not throw from a lease destructor. Failed device
    // retirement is handled by the runtime's existing fault domain.
    try {
      if (executor)
        executor->deallocate_memory_on_device(allocation);
    } catch (...) {
    }
  }
};

#endif

struct LayoutNode {
  int parent{-1};
  int type{0};
  std::string dtype;
  std::vector<int> shape;
  std::size_t cell_size{0};
  std::size_t offset{0};
  TI_IO_DEF(parent, type, dtype, shape, cell_size, offset);
};
struct Layout {
  int version{1};
  std::size_t root_size{0};
  std::vector<LayoutNode> nodes;
  TI_IO_DEF(version, root_size, nodes);
};

}  // namespace

struct capi::DenseSNodeLayout {
  std::pair<std::string, std::string> key;
  std::size_t root_size{0};
  std::shared_ptr<const taichi::lang::DenseSNodeSchema> schema;
  std::unique_ptr<taichi::lang::SNode> root;
  std::vector<std::vector<taichi::lang::SNode *>> recipe_nodes;
  std::string layout;

  // Only address-independent results of member validation live here.
  // All lookups and insertions run under the runtime submission mutex.
  using MemberKey = std::tuple<std::string, TiDataType, uint32_t, uint32_t,
                               uint32_t>;
  struct Member {
    TiNdShape shape;
    bool scalar_axes;
    uint64_t offset;
    uint64_t bytes;
    std::shared_ptr<const taichi::lang::storage::DenseStorageLayoutSpec> affine;
  };
  mutable std::map<MemberKey, Member> members;
  mutable std::size_t selection_bytes{0};
};

struct capi::DenseSNodeGroup {
  std::shared_ptr<const DenseSNodeLayout> compiled;
  std::shared_ptr<Runtime::BorrowedMemory> storage;
};

#ifdef TI_WITH_LLVM
std::size_t capi::LlvmRuntime::compile_dense_snode_layout(
    taichi::lang::SNode &root) {
  using namespace taichi::lang;
  auto *context = executor_->get_llvm_context();
  StructCompilerLLVM compiler(arch, executor_->get_config(), context,
                              context->new_module("component_layout"), -1);
  compiler.run_layout(root, /*emit_stubs=*/false);
  return compiler.root_size;
}

std::pair<taichi::lang::DeviceAllocation, std::shared_ptr<void>>
capi::LlvmRuntime::allocate_dense_snode_storage(std::size_t size) {
  auto owner = std::make_shared<GroupAllocation>();
  owner->allocation =
      executor_->allocate_memory_on_device(size, result_buffer, true);
  owner->executor = executor_;
  return {owner->allocation, owner};
}
#endif

std::size_t Runtime::compile_dense_snode_layout(taichi::lang::SNode &) {
  throw std::invalid_argument(
      "Dense SNode groups are unsupported on this backend");
}

std::pair<taichi::lang::DeviceAllocation, std::shared_ptr<void>>
Runtime::allocate_dense_snode_storage(std::size_t) {
  throw std::invalid_argument(
      "Dense SNode storage is unsupported on this backend");
}

TiMemory Runtime::create_dense_snode_group(const std::string &schema_json,
                                           const std::string &dimensions) {
  using namespace taichi::lang;
  std::lock_guard<std::recursive_mutex> lock(submission_mutex());
  // Match the complete inputs within this runtime. A different encoding
  // may miss, but can never bypass validation with different dimensions.
  auto key = std::make_pair(schema_json, dimensions);
  auto group = std::make_shared<capi::DenseSNodeGroup>();
  const auto found = dense_layouts_.find(key);
  if (found != dense_layouts_.end())
    group->compiled = found->second.lock();
  const bool create_layout = !group->compiled;
  if (create_layout) {
    // A resize changes the projected tree, not its construction recipe.
    // All sizes of the exact same schema are adjacent in the live index.
    // Borrow only the immutable recipe, never the peer's nodes or offsets.
    std::shared_ptr<const DenseSNodeSchema> schema;
    auto first = dense_layouts_.lower_bound({schema_json, {}});
    if (first != dense_layouts_.end() && first->first.first == schema_json) {
      if (auto sibling = first->second.lock())
        schema = sibling->schema;
    }
    if (!schema) {
      schema = std::make_shared<const DenseSNodeSchema>(
          DenseSNodeSchema::from_json(schema_json));
      if (schema->version == 4)
        throw std::invalid_argument(
            "Sparse activation storage requires a native SNode tree");
    }
    const auto bindings = liong::json::parse_complete(dimensions);
    if (!bindings.is_obj())
      throw std::invalid_argument(
          "Dense dimensions must be an object of integers");
    std::map<std::string, int> extents;
    for (const auto &[name, value] : bindings.fields()) {
      if (value.ty != liong::json::L_JSON_INT || value.num_int <= 0 ||
          value.num_int > std::numeric_limits<int>::max())
        throw std::invalid_argument(
            "Dense dimension must be a positive i32 integer");
      extents.emplace(name, static_cast<int>(value.num_int));
    }
    auto compiled = std::make_shared<capi::DenseSNodeLayout>();
    compiled->key = std::move(key);
    compiled->root =
        schema->instantiate_projected(extents, compiled->recipe_nodes);
    if (!extents.empty())
      compiled->schema = std::move(schema);
    Layout layout;
    layout.root_size = compile_dense_snode_layout(*compiled->root);
    std::vector<SNode *> nodes;
    std::vector<int> parents;
    std::function<void(SNode &, int)> collect = [&](SNode &node, int parent) {
      const auto index = static_cast<int>(nodes.size());
      nodes.push_back(&node);
      parents.push_back(parent);
      for (auto &child : node.ch)
        collect(*child, index);
    };
    collect(*compiled->root, -1);
    if (!layout.root_size)
      throw std::invalid_argument("Dense group requires nonempty storage");
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      const auto &node = *nodes[i];
      LayoutNode entry;
      entry.parent = parents[i];
      entry.type = static_cast<int>(node.type);
      entry.dtype = node.dt->to_string();
      for (int axis = 0; axis < node.num_active_indices; ++axis)
        entry.shape.push_back(node.shape_along_axis(axis));
      entry.cell_size = node.cell_size_bytes;
      entry.offset = node.offset_bytes_in_parent_cell;
      layout.nodes.push_back(std::move(entry));
    }
    compiled->layout = liong::json::print(liong::json::serialize(layout));
    compiled->root_size = layout.root_size;
    group->compiled = std::move(compiled);
  }
  const auto size = group->compiled->root_size;
  group->storage = std::make_shared<Runtime::BorrowedMemory>();
  // The backend owns allocation and zeroing; all aliases share this lease.
  auto [allocation, owner] = allocate_dense_snode_storage(size);
  group->storage->owner = std::move(owner);
  const auto handle = register_memory(allocation, size, false, 0,
                                      {}, 0, false, group->storage);
  try {
    dense_groups_.emplace(handle, group);
    if (create_layout)
      dense_layouts_.insert_or_assign(group->compiled->key, group->compiled);
  } catch (...) {
    dense_groups_.erase(handle);
    Runtime::free_memory(handle);
    throw;
  }
  return handle;
}

const std::string &Runtime::dense_snode_group_layout(TiMemory handle) {
  get_memory(handle);
  const auto found = dense_groups_.find(handle);
  if (found == dense_groups_.end())
    throw MemoryBindingError(
        "Memory is not a live dense SNode group of this runtime");
  return found->second->compiled->layout;
}

namespace {
capi::DenseSNodeLayout::Member project_member(
    const capi::DenseSNodeLayout &compiled,
    const std::string &text,
    TiDataType dtype,
    const TiNdShape &element_shape) {
  using namespace taichi::lang;
  TiNdArray array{};
  array.elem_type = dtype;
  array.elem_shape = element_shape;
  // Reuse the ordinary ndarray ABI's extent and checked byte-product rules.
  // The actual tree/placement validates the number of lanes, not a fixed cap.
  const auto element_layout = capi::ndarray_storage_layout(array);
  const uint64_t width = element_layout.alignment;
  const uint64_t lanes = element_layout.element_bytes / width;
  const auto selection = liong::json::parse_complete(text);
  bool scalar_axes = false;
  bool schema_nodes = false;
  if (selection.is_obj()) {
    schema_nodes = selection.obj.inner.count("schema_nodes") != 0;
    if (selection.obj.inner.size() != 2 ||
        (!schema_nodes && !selection.obj.inner.count("paths")) ||
        !selection.obj.inner.count("scalar_axes") ||
        !selection["scalar_axes"].is_bool())
      throw MemoryBindingError("Invalid Dense member scalar-axis projection");
    scalar_axes = selection["scalar_axes"].b;
  }
  const auto &paths_json =
      selection.is_obj() ? selection[schema_nodes ? "schema_nodes" : "paths"]
                         : selection;
  if (!paths_json.is_arr())
    throw MemoryBindingError("Dense member paths must be an array");
  std::vector<std::vector<int>> paths;
  std::vector<SNode *> selected_nodes;
  if (schema_nodes) {
    std::set<int> seen;
    for (const auto &index : paths_json.elems()) {
      if (index.ty != liong::json::L_JSON_INT || index.num_int < 0 ||
          index.num_int >= compiled.recipe_nodes.size() ||
          !seen.insert(static_cast<int>(index.num_int)).second)
        throw MemoryBindingError(
            "Dense member requires distinct valid recipe nodes");
      const auto &expanded = compiled.recipe_nodes[index.num_int];
      if (expanded.empty() || expanded.front()->type != SNodeType::place)
        throw MemoryBindingError(
            "Dense recipe member must select scalar or tensor places");
      selected_nodes.insert(selected_nodes.end(), expanded.begin(),
                            expanded.end());
    }
  } else {
    for (const auto &path_json : paths_json.elems()) {
      if (!path_json.is_arr())
        throw MemoryBindingError("Dense member path must be an integer array");
      std::vector<int> path;
      for (const auto &index : path_json.elems()) {
        if (index.ty != liong::json::L_JSON_INT || index.num_int < 0 ||
            index.num_int > std::numeric_limits<int>::max())
          throw MemoryBindingError(
              "Dense member path requires nonnegative native child indices");
        path.push_back(static_cast<int>(index.num_int));
      }
      paths.push_back(std::move(path));
    }
  }
  if (lanes != (schema_nodes ? selected_nodes.size() : paths.size()))
    throw MemoryBindingError(
        "Dense member element shape differs from component paths");
  const auto scalar_type = capi::ndarray_scalar_type(dtype);
  std::vector<SNode *> leaves;
  for (std::size_t lane = 0; lane < lanes; ++lane) {
    auto *node = schema_nodes ? selected_nodes[lane] : compiled.root.get();
    if (!schema_nodes) {
      for (int child : paths[lane]) {
        if (child < 0 || static_cast<std::size_t>(child) >= node->ch.size())
          throw MemoryBindingError(
              "Dense member path is outside the group schema");
        node = node->ch[child].get();
      }
    }
    if (node->type != SNodeType::place || node->dt != scalar_type)
      throw MemoryBindingError(
          "Dense member path/type does not select a declared scalar place");
    leaves.push_back(node);
  }
  const auto tensor_layout = dense_snode_tensor_layout(leaves);
  const auto &member_layout = tensor_layout.member;
  const uint64_t offset = member_layout.offset;
  array.shape.dim_count = member_layout.shape.size();
  if (array.shape.dim_count > 16)
    throw MemoryBindingError("Dense member rank exceeds the argument ABI");
  for (uint32_t i = 0; i < array.shape.dim_count; ++i)
    array.shape.dims[i] = member_layout.shape[i];
  capi::ndarray_storage_layout(
      array);  // Validate logical shape/products independently.
  auto layout = std::make_shared<storage::DenseStorageLayoutSpec>();
  layout->scalar_type = scalar_type;
  layout->index_shape.assign(array.shape.dims,
                             array.shape.dims + array.shape.dim_count);
  layout->element_shape.assign(element_shape.dims,
                               element_shape.dims + element_shape.dim_count);
  auto strides = [](const std::vector<int64_t> &shape, uint64_t stride) {
    std::vector<int64_t> result(shape.size());
    for (std::size_t i = shape.size(); i-- > 0;) {
      if (stride > uint64_t(std::numeric_limits<int64_t>::max()) ||
          (shape[i] &&
           stride > uint64_t(std::numeric_limits<int64_t>::max()) / shape[i]))
        throw MemoryBindingError(
            "Dense member stride exceeds native address range");
      result[i] = stride;
      stride *= shape[i];
    }
    return result;
  };
  layout->index_strides_bytes = member_layout.strides;
  layout->element_strides_bytes =
      strides(layout->element_shape, tensor_layout.lane_stride);
  auto analysis = storage::analyze_dense_storage_layout(*layout);
  if (!analysis || analysis.properties.has_negative_stride ||
      analysis.properties.uniqueness !=
          storage::StorageMappingUniqueness::kProvenUnique ||
      analysis.properties.reachable_begin != 0)
    throw MemoryBindingError("Dense member has an unqualified affine mapping");
  if (scalar_axes) {
    *layout = storage::scalarize_dense_storage_layout(std::move(*layout));
    if (layout->index_shape.size() > 16)
      throw MemoryBindingError("Scalarized Dense member rank exceeds the argument ABI");
    analysis = storage::analyze_dense_storage_layout(*layout);
    if (!analysis || analysis.properties.has_negative_stride ||
        analysis.properties.uniqueness != storage::StorageMappingUniqueness::kProvenUnique)
      throw MemoryBindingError("Dense member scalar projection has an invalid mapping");
    array.shape = {};
    array.shape.dim_count = layout->index_shape.size();
    for (uint32_t i = 0; i < array.shape.dim_count; ++i)
      array.shape.dims[i] = layout->index_shape[i];
    array.elem_shape = {};
    capi::ndarray_storage_layout(array);
  }
  return {array.shape, scalar_axes, offset,
          uint64_t(analysis.properties.reachable_end),
          analysis.properties.ndarray_abi_compatible ? nullptr : layout};
}
}  // namespace

TiNdArray Runtime::dense_snode_group_member(TiMemory handle,
                                            const std::string &text,
                                            TiDataType dtype,
                                            const TiNdShape &element_shape) {
  dense_snode_group_layout(handle);  // Validate the current owner on every use.
  const auto &group = dense_groups_.at(handle);
  const auto &compiled = *group->compiled;
  const auto rank = element_shape.dim_count;
  if (rank > 2)
    throw MemoryBindingError(
        "Dense member requires a scalar/vector/matrix element");
  // The complete selector distinguishes schema nodes, paths and scalar axes.
  // Ignore unused ABI padding, but never collapse equal lane counts.
  capi::DenseSNodeLayout::MemberKey key{
      text, dtype, rank, rank ? element_shape.dims[0] : 0,
      rank == 2 ? element_shape.dims[1] : 0};
  const auto it = compiled.members.find(key);
  const bool hit = it != compiled.members.end();
  const auto member = hit ? it->second
                          : project_member(compiled, text, dtype, element_shape);
  const auto source = get_memory(handle);
  if (member.offset > source.size || member.bytes > source.size - member.offset)
    throw MemoryBindingError(
        "Dense member exceeds its compiled root allocation");
  // Alternate projections and encodings must not grow with request history.
  // Bound both the number of records and their variable-length selector text
  // by the compiled tree. Excess requests still use full validation.
  if (!hit && compiled.members.size() < compiled.recipe_nodes.size() &&
      text.size() <= compiled.layout.size() - compiled.selection_bytes) {
    compiled.members.emplace(std::move(key), member);
    compiled.selection_bytes += text.size();
  }
  TiNdArray array{};
  array.elem_type = dtype;
  array.shape = member.shape;
  if (!member.scalar_axes)
    array.elem_shape = element_shape;
  array.memory = register_memory(
      source.allocation, member.bytes, false, member.offset, {}, member.offset,
      false, group->storage, member.affine);
  return array;
}

void Runtime::free_dense_group(TiMemory handle) {
  std::lock_guard<std::recursive_mutex> lock(submission_mutex());
  const auto found = dense_groups_.find(handle);
  if (found == dense_groups_.end())
    return;
  // Member retirement removes its own prepared/native users first. Only
  // after the last member has gone can we limit the untracked wait to the
  // ordinary stream. The root itself may still be a prepared copy operand:
  // retire_borrowed_memory below must drain those exact dependencies too.
#if defined(TI_WITH_LLVM) && defined(TI_WITH_CUDA)
  auto *llvm = dynamic_cast<capi::LlvmRuntime *>(this);
  bool root_only = false;
  if (llvm && arch == taichi::Arch::cuda) {
    std::lock_guard<std::mutex> registry_lock(memory_mutex_);
    root_only = found->second->storage->first == handle &&
                !memories_.at(handle).next;
  }
  if (root_only)
    llvm->wait_for_dense_root();
  else
#endif
    wait();
  // Existing retirement drains every alias's prepared/native users before
  // revoking the family and releasing its actual allocation owner.
  retire_borrowed_memory(found->second->storage);
  // All layout owners are groups in this runtime, under submission_mutex.
  const auto &compiled = found->second->compiled;
  if (compiled.use_count() == 1)
    dense_layouts_.erase(compiled->key);
  dense_groups_.erase(found);
}

void Runtime::retire_dense_groups() {
  while (!dense_groups_.empty())
    free_memory(dense_groups_.begin()->first);
}
void Runtime::abandon_dense_groups() {
  dense_layouts_.clear();
  // Keep leases alive if the device could not prove retirement.
  if (!dense_groups_.empty())
    (void)new decltype(dense_groups_)(std::move(dense_groups_));
}

namespace {
Runtime &dense_runtime(TiRuntime handle) {
  return *reinterpret_cast<Runtime *>(handle);
}
}  // namespace

TiMemory ti_create_dense_snode_group_ext(TiRuntime runtime,
                                         const char *schema,
                                         const char *dimensions) {
  TiMemory out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(schema);
  TI_CAPI_ARGUMENT_NULL_RV(dimensions);
  out = dense_runtime(runtime).create_dense_snode_group(schema, dimensions);
  TI_CAPI_TRY_CATCH_END();
  return out;
}

void ti_get_dense_snode_group_layout_ext(TiRuntime runtime,
                                         TiMemory group,
                                         uint64_t *size,
                                         char *json) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(group);
  TI_CAPI_ARGUMENT_NULL(size);
  auto &owner = dense_runtime(runtime);
  std::lock_guard<std::recursive_mutex> lock(owner.submission_mutex());
  const auto &text = owner.dense_snode_group_layout(group);
  const auto capacity = *size;
  *size = text.size() + 1;
  if (json) {
    if (capacity < *size)
      throw std::invalid_argument("Dense layout output buffer is too small");
    std::memcpy(json, text.c_str(), *size);
  }
  TI_CAPI_TRY_CATCH_END();
}

void ti_get_dense_snode_group_member_ext(TiRuntime runtime,
                                         TiMemory group,
                                         const char *paths,
                                         TiDataType dtype,
                                         const TiNdShape *element_shape,
                                         TiNdArray *array) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(group);
  TI_CAPI_ARGUMENT_NULL(paths);
  TI_CAPI_ARGUMENT_NULL(element_shape);
  TI_CAPI_ARGUMENT_NULL(array);
  auto &owner = dense_runtime(runtime);
  std::lock_guard<std::recursive_mutex> lock(owner.submission_mutex());
  *array = owner.dense_snode_group_member(group, paths, dtype, *element_shape);
  TI_CAPI_TRY_CATCH_END();
}
