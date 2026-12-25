#include "taichi/runtime/gfx/aot_snode_resources.h"

#include <limits>
#include <stdexcept>
#include <type_traits>
#include <map>
#include "taichi/codegen/spirv/snode_struct_compiler.h"
#include "taichi/codegen/spirv/sparse_grid_layout.h"
#include "taichi/ir/snode.h"

namespace taichi::lang::gfx {
namespace {

using liong::json::JsonArray;
using liong::json::JsonObject;
using liong::json::JsonValue;

constexpr uint64_t max_grid_bytes = std::numeric_limits<uint32_t>::max();

uint32_t grid_cells(const std::vector<uint32_t> &shape) {
  uint64_t cells = 1;
  for (auto size : shape) {
    if (!size || cells > (max_grid_bytes / 4) / size)
      throw std::invalid_argument("Vulkan sparse grid exceeds shader addressing");
    cells *= size;
  }
  return static_cast<uint32_t>(cells);
}

// A deterministic independent pool starts with one watermark word, then
// the aligned ambient block. Its offset is the block alignment.
uint32_t block_stride(uint32_t cells, uint32_t element, uint32_t alignment) {
  if (!element || element % 4 || (alignment != 4 && alignment != 8) ||
      element % alignment)
    throw std::invalid_argument("Invalid Vulkan sparse block element layout");
  const uint64_t mask = ((uint64_t(cells) + 31) / 32) * 4;
  const auto bytes = uint64_t(cells) * element + mask;
  const auto stride = (bytes + alignment - 1) / alignment * alignment;
  if (stride > max_grid_bytes - alignment)
    throw std::invalid_argument("Vulkan sparse block exceeds shader addressing");
  return static_cast<uint32_t>(stride);
}

// Work from the fixed leaf payload outwards. A child container includes
// its own aligned mask and becomes the element of the next outer block.
struct BlockGeometry {
  uint32_t stride;
  uint32_t volume;
};

BlockGeometry block_geometry(const AotSNodeTreeResources &tree,
                             const spirv::SparseGridLayout *grid = nullptr,
                             std::vector<uint32_t> *words = nullptr) {
  const auto alignment = tree.resources.pointer_pools.front().contract.ambient_offset;
  BlockGeometry result{tree.block_element_bytes, 1};
  for (size_t i = tree.blocks.size(); i-- > 0;) {
    const auto &block = tree.blocks[i];
    const auto cells = grid_cells(block.shape);
    if (result.volume > (max_grid_bytes / 4) / cells)
      throw std::invalid_argument("Vulkan sparse blocks exceed shader addressing");
    result.volume *= cells;
    result.stride = block_stride(cells, result.stride, alignment);
    if (words) {
      const auto &offset = grid->blocks[i];
      (*words)[words->size() - offset.stride] = result.stride;
      (*words)[words->size() - offset.cells()] = cells;
      for (size_t k = 0; k < block.shape.size(); ++k)
        if (block.axes & (1u << k))
          (*words)[words->size() - offset.axis(k)] = block.shape[k];
    }
  }
  return result;
}

bool is_dense_tree(const SNode *node, bool plain_storage = false) {
  if (node->need_activation() ||
      (plain_storage && node->type != SNodeType::root &&
       node->type != SNodeType::dense && node->type != SNodeType::place))
    return false;
  for (const auto &child : node->ch)
    if (!is_dense_tree(child.get(), plain_storage))
      return false;
  return true;
}

template <typename T>
T read_integer(const JsonValue &value) {
  if (value.ty != liong::json::L_JSON_INT)
    throw std::invalid_argument(
        "SNode resource integer has a noninteger value");
  const int64_t number = value.num_int;
  if constexpr (std::is_unsigned_v<T>) {
    if (number < 0 || uint64_t(number) > std::numeric_limits<T>::max())
      throw std::invalid_argument("SNode resource integer is out of range");
  } else {
    if (number < std::numeric_limits<T>::min() ||
        number > std::numeric_limits<T>::max())
      throw std::invalid_argument("SNode resource integer is out of range");
  }
  return static_cast<T>(number);
}

struct Reader {
  const JsonObject &object;
  template <typename T>
  void operator()(const char *name, T &value) const {
    const auto &json = object.inner.at(name);
    if constexpr (std::is_enum_v<T>) {
      value = static_cast<T>(read_integer<std::underlying_type_t<T>>(json));
    } else if constexpr (std::is_same_v<T, bool>) {
      value = static_cast<bool>(json);
    } else if constexpr (std::is_integral_v<T>) {
      value = read_integer<T>(json);
    } else {
      static_assert(std::is_floating_point_v<T>);
      if (json.ty == liong::json::L_JSON_INT)
        value = static_cast<T>(json.num_int);
      else if (json.ty == liong::json::L_JSON_FLOAT)
        value = static_cast<T>(json.num_float);
      else
        throw std::invalid_argument("SNode resource fraction is not numeric");
    }
  }
};

struct Writer {
  JsonObject object;
  template <typename T>
  void operator()(const char *name, const T &value) {
    if constexpr (std::is_enum_v<T>) {
      (*this)(name, static_cast<std::underlying_type_t<T>>(value));
    } else {
      if constexpr (std::is_integral_v<T> && std::is_unsigned_v<T>) {
        if (uint64_t(value) > uint64_t(std::numeric_limits<int64_t>::max()))
          throw std::invalid_argument(
              "SNode resource integer exceeds the JSON representation");
      }
      object.inner.emplace(name, JsonValue(value));
    }
  }
};

// Keep the allocator codec in this translation unit, without pulling JSON
// serializers into the SPIR-V codegen's shared POD header.
template <typename Io, typename Contract>
void pointer_fields(Io &io, Contract &c) {
  io("watermark_offset", c.watermark_offset);
  io("pool_data_offset", c.pool_data_offset);
  io("pool_capacity", c.pool_capacity);
  io("cell_stride_bytes", c.cell_stride_bytes);
  io("has_freelist", c.has_freelist);
  io("freelist_head_offset", c.freelist_head_offset);
  io("freelist_links_offset", c.freelist_links_offset);
  io("has_ambient_zone", c.has_ambient_zone);
  io("ambient_offset", c.ambient_offset);
  io("snode_id", c.snode_id);
  io("alloc_protocol", c.alloc_protocol);
  io("pool_fraction", c.pool_fraction);
  io("pool_buffer_binding_id", c.pool_buffer_binding_id);
  io("allocator_kind", c.allocator_kind);
  io("chunk_log2_capacity", c.chunk_log2_capacity);
  io("max_chunks", c.max_chunks);
  io("chunk_descriptor_array_first_binding",
     c.chunk_descriptor_array_first_binding);
  io("deterministic_slot", c.deterministic_slot);
}

template <typename Io, typename Watch>
void watch_fields(Io &io, Watch &watch) {
  io("snode_id", watch.snode_id);
  io("overflow_offset", watch.overflow_offset);
  io("active_count_offset", watch.active_count_offset);
}

const std::vector<JsonValue> &array(const JsonObject &object,
                                    const char *name) {
  const auto &value = object.inner.at(name);
  if (!value.is_arr())
    throw std::invalid_argument("SNode resource sequence is not an array");
  return value.arr.inner;
}

}  // namespace

AotSNodeTreeResources::StorageKind AotSNodeTreeResources::classify_storage(
    const SNode *root) {
  if (!root)
    throw std::invalid_argument("Missing compiled SNode root");
  return !is_dense_tree(root) ? StorageKind::Sparse
      : is_dense_tree(root, true) ? StorageKind::PlainDense
                                 : StorageKind::PackedDense;
}

AotSNodeTreeResources AotSNodeTreeResources::from_compiled(
    int tree_id, const spirv::CompiledSNodeStructs &compiled) {
  AotSNodeTreeResources result;
  result.producer_tree_id = tree_id;
  result.storage_kind = classify_storage(compiled.root);
  result.resources = describe_snode_tree_resources(compiled);
  if (compiled.root->ch.size() == 1) {
    const auto &node = *compiled.root->ch.front();
    result.runtime_axes = node.vulkan_runtime_axes;
    // Axis bits refer to the physical i/j/k/l positions. A layer that
    // skips an axis contributes a factor of one on that axis.
    auto rank = [](const SNode &layer) {
      return layer.num_active_indices
                 ? layer.physical_index_position[layer.num_active_indices - 1] + 1
                 : 0;
    };
    if (const auto *block = node.vulkan_runtime_block()) {
      for (;;) {
        Block level{block->vulkan_runtime_axes, {}};
        for (int axis = 0; axis < rank(*block); ++axis)
          level.shape.push_back(block->extractors[axis].shape);
        result.blocks.push_back(std::move(level));
        if (block->ch.size() != 1 || block->ch.front()->type != SNodeType::bitmasked)
          break;
        block = block->ch.front().get();
      }
      for (const auto &child : block->ch)
        if (!child->is_place())
          throw std::invalid_argument("Expected a single chain of Vulkan blocks");
      result.block_element_bytes = static_cast<uint32_t>(
          compiled.snode_descriptors.at(block->id).cell_stride);
    }
    if (result.runtime_axes || !result.blocks.empty()) {
      const size_t width =
          result.blocks.empty() ? rank(node) : result.blocks.back().shape.size();
      for (auto &level : result.blocks)
        level.shape.resize(width, 1);
      for (size_t axis = 0; axis < width; ++axis)
        result.pointer_shape.push_back(node.extractors[axis].shape);
    }
  }
  result.validate();
  return result;
}

std::string AotSNodeTreeResources::normalized_layout_json() const {
  validate();
  auto normalized = *this;
  normalized.producer_tree_id = 0;
  std::map<int, int> ids;
  for (int &id : normalized.resources.snode_ids) {
    const int local = static_cast<int>(ids.size());
    ids.emplace(id, local);
    id = local;
  }
  for (auto &pool : normalized.resources.pointer_pools) {
    auto &c = pool.contract;
    c.snode_id = ids.at(c.snode_id);
    if (c.pool_buffer_binding_id >= 0)
      c.pool_buffer_binding_id = ids.at(c.pool_buffer_binding_id);
  }
  for (auto &watch : normalized.resources.hash_watches)
    watch.snode_id = ids.at(watch.snode_id);
  return liong::json::print(liong::json::serialize(normalized));
}

void AotSNodeTreeResources::validate() const {
  if (producer_tree_id < 0 || resources.snode_ids.empty())
    throw std::invalid_argument("AOT SNode resource identity is missing");
  if (storage_kind != StorageKind::PlainDense &&
      storage_kind != StorageKind::PackedDense &&
      storage_kind != StorageKind::Sparse)
    throw std::invalid_argument("Unknown AOT SNode storage kind");
  if (storage_kind != StorageKind::Sparse &&
      (resources.listgen_capacity_entries != 0 ||
       !resources.pointer_pools.empty() || !resources.hash_watches.empty()))
    throw std::invalid_argument("Dense AOT storage contains sparse resources");
  validate_snode_tree_resources(resources);
  if (runtime_axes || !pointer_shape.empty() || !blocks.empty() || block_element_bytes) {
    if ((!runtime_axes && blocks.empty()) || pointer_shape.empty() ||
        pointer_shape.size() > 4 || (runtime_axes >> pointer_shape.size()))
      throw std::invalid_argument("Invalid Vulkan pointer axis mask");
    bool varies = false;
    for (const auto &block : blocks) {
      if (block.shape.size() != pointer_shape.size() || (block.axes >> block.shape.size()))
        throw std::invalid_argument("Invalid Vulkan block axis mask");
      varies |= block.axes != 0;
    }
    if (varies != !blocks.empty() || varies != (block_element_bytes != 0))
      throw std::invalid_argument("Invalid Vulkan sparse block layout");
    if (storage_kind != StorageKind::Sparse || resources.pointer_pools.size() != 1 ||
        !resources.hash_watches.empty())
      throw std::invalid_argument("Expected a single Vulkan pointer grid pool");
    const auto &pool = resources.pointer_pools.front();
    const auto &c = pool.contract;
    const auto slots = grid_cells(pointer_shape);
    if (!blocks.empty()) {
      const auto geometry = block_geometry(*this);
      if (c.watermark_offset || c.cell_stride_bytes != geometry.stride ||
          c.pool_data_offset != c.ambient_offset + geometry.stride ||
          resources.listgen_capacity_entries != uint64_t(slots) * geometry.volume)
        throw std::invalid_argument("Incompatible Vulkan sparse block layout");
    }
    if (!c.deterministic_slot || c.has_freelist || !c.has_ambient_zone ||
        c.ambient_offset >= c.pool_data_offset || c.pool_buffer_binding_id < 0 ||
        slots != c.pool_capacity || resources.root_size != 4ull * c.pool_capacity ||
        !resources.listgen_capacity_entries ||
        resources.listgen_capacity_entries % c.pool_capacity ||
        pool.independent_size != c.pool_data_offset + uint64_t(c.pool_capacity) * c.cell_stride_bytes)
      throw std::invalid_argument("Incompatible Vulkan sparse grid layout");
  }
}

SNodeTreeResourceSource AotSNodeTreeResources::source() const {
  SNodeTreeResourceSource result{producer_tree_id, &resources};
  spirv::SparseGridLayout grid(runtime_axes);
  for (const auto &block : blocks)
    grid.append(block.axes);
  auto &words = result.inner_extents;
  words.resize(grid.words);
  for (size_t i = 1; i < pointer_shape.size(); ++i)
    if (runtime_axes & (1u << i))
      words[words.size() - grid.pointer_axis(i)] = pointer_shape[i];
  if (!blocks.empty())
    block_geometry(*this, &grid, &words);
  return result;
}

AotSNodeTreeResources AotSNodeTreeResources::bind_shape(
    const std::vector<uint32_t> &axes) const {
  // Zero is the internal representation of a null (fixed) axis binding.
  if ((!runtime_axes && blocks.empty()) ||
      axes.size() != pointer_shape.size() * (1 + blocks.size()))
    throw std::invalid_argument("Unexpected Vulkan sparse grid rank");
  auto result = *this;
  auto &layout = result.resources;
  auto &pool = layout.pointer_pools.front();
  auto &c = pool.contract;
  size_t cursor = 0;
  auto bind = [&](std::vector<uint32_t> &shape, uint32_t mask) {
    for (size_t i = 0; i < shape.size(); ++i) {
      const auto size = axes[cursor++];
      if (bool(mask & (1u << i)) != bool(size))
        throw std::invalid_argument("Missing or unexpected Vulkan sparse axis");
      if (size)
        shape[i] = size;
    }
  };
  bind(result.pointer_shape, runtime_axes);
  const uint64_t capacity = grid_cells(result.pointer_shape);
  auto inner = layout.listgen_capacity_entries / c.pool_capacity;
  if (!blocks.empty()) {
    for (auto &block : result.blocks)
      bind(block.shape, block.axes);
    const auto geometry = block_geometry(result);
    inner = geometry.volume;
    c.cell_stride_bytes = geometry.stride;
    c.pool_data_offset = c.ambient_offset + c.cell_stride_bytes;
  }
  if (capacity > (max_grid_bytes - c.pool_data_offset) / c.cell_stride_bytes ||
      capacity > (max_grid_bytes / 4 - 1) / inner)
    throw std::invalid_argument("Vulkan sparse grid exceeds shader addressing");
  layout.root_size = 4 * capacity;
  layout.listgen_capacity_entries = capacity * inner;
  c.pool_capacity = static_cast<uint32_t>(capacity);
  pool.independent_size = c.pool_data_offset + capacity * c.cell_stride_bytes;
  result.validate();
  return result;
}

JsonValue AotSNodeTreeResources::json_serialize_fields() const {
  validate();
  Writer writer;
  writer("producer_tree_id", producer_tree_id);
  writer("storage_kind", storage_kind);
  if (runtime_axes || !blocks.empty()) {
    writer("runtime_axes", runtime_axes);
    JsonArray axes;
    for (auto size : pointer_shape)
      axes.inner.emplace_back(JsonValue(size));
    writer.object.inner.emplace("pointer_shape", JsonValue(std::move(axes)));
  }
  if (!blocks.empty()) {
    writer("block_element_bytes", block_element_bytes);
    JsonArray levels;
    for (const auto &block : blocks) {
      Writer level;
      level("axes", block.axes);
      JsonArray shape;
      for (auto extent : block.shape)
        shape.inner.emplace_back(JsonValue(extent));
      level.object.inner.emplace("shape", JsonValue(std::move(shape)));
      levels.inner.emplace_back(JsonValue(std::move(level.object)));
    }
    writer.object.inner.emplace("blocks", JsonValue(std::move(levels)));
  }
  writer("root_size", resources.root_size);
  writer("listgen_capacity_entries", resources.listgen_capacity_entries);
  JsonArray ids, pools, watches;
  for (int id : resources.snode_ids)
    ids.inner.emplace_back(id);
  for (const auto &pool : resources.pointer_pools) {
    Writer entry, contract;
    pointer_fields(contract, pool.contract);
    entry("independent_size", pool.independent_size);
    entry.object.inner.emplace("contract",
                               JsonValue(std::move(contract.object)));
    pools.inner.emplace_back(std::move(entry.object));
  }
  for (const auto &watch : resources.hash_watches) {
    Writer entry;
    watch_fields(entry, watch);
    if (watch.tombstone_offset == static_cast<std::size_t>(-1))
      entry("tombstone_offset", int64_t(-1));
    else
      entry("tombstone_offset", watch.tombstone_offset);
    watches.inner.emplace_back(std::move(entry.object));
  }
  writer.object.inner.emplace("snode_ids", JsonValue(std::move(ids)));
  writer.object.inner.emplace("pointer_pools", JsonValue(std::move(pools)));
  writer.object.inner.emplace("hash_watches", JsonValue(std::move(watches)));
  return JsonValue(std::move(writer.object));
}

void AotSNodeTreeResources::json_deserialize_fields(const JsonObject &object,
                                                    bool strict) {
  // Every v6 envelope member is required, including under the legacy loader's
  // permissive outer parser. Do not silently synthesize a missing pool policy.
  AotSNodeTreeResources decoded;
  Reader reader{object};
  reader("producer_tree_id", decoded.producer_tree_id);
  reader("storage_kind", decoded.storage_kind);
  if (object.inner.count("runtime_axes") || object.inner.count("pointer_shape")) {
    reader("runtime_axes", decoded.runtime_axes);
    for (const auto &value : array(object, "pointer_shape"))
      decoded.pointer_shape.push_back(read_integer<uint32_t>(value));
    if (decoded.pointer_shape.empty())
      throw std::invalid_argument("Missing Vulkan pointer shape");
  }
  if (object.inner.count("blocks") || object.inner.count("block_element_bytes")) {
    reader("block_element_bytes", decoded.block_element_bytes);
    for (const auto &value : array(object, "blocks")) {
      const auto &level = static_cast<const JsonObject &>(value);
      Block block{};
      Reader{level}("axes", block.axes);
      for (const auto &extent : array(level, "shape"))
        block.shape.push_back(read_integer<uint32_t>(extent));
      decoded.blocks.push_back(std::move(block));
    }
    if (decoded.blocks.empty())
      throw std::invalid_argument("Missing Vulkan sparse blocks");
  }
  reader("root_size", decoded.resources.root_size);
  reader("listgen_capacity_entries",
         decoded.resources.listgen_capacity_entries);
  for (const auto &value : array(object, "snode_ids"))
    decoded.resources.snode_ids.push_back(read_integer<int>(value));
  for (const auto &value : array(object, "pointer_pools")) {
    SNodeTreeResources::PointerPool pool;
    Reader entry{static_cast<const JsonObject &>(value)};
    Reader contract{static_cast<const JsonObject &>(value["contract"])};
    pointer_fields(contract, pool.contract);
    entry("independent_size", pool.independent_size);
    decoded.resources.pointer_pools.push_back(pool);
  }
  for (const auto &value : array(object, "hash_watches")) {
    SNodeTreeResources::HashWatch watch;
    Reader entry{static_cast<const JsonObject &>(value)};
    watch_fields(entry, watch);
    const auto &offset = value["tombstone_offset"];
    watch.tombstone_offset =
        offset.ty == liong::json::L_JSON_INT && offset.num_int == -1
            ? static_cast<std::size_t>(-1)
            : read_integer<std::size_t>(offset);
    decoded.resources.hash_watches.push_back(watch);
  }
  decoded.validate();
  *this = std::move(decoded);
}

}  // namespace taichi::lang::gfx
