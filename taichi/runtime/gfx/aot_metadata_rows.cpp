#include "taichi/runtime/gfx/aot_metadata_rows.h"

#include <unordered_map>
#include <unordered_set>
#include "external/PicoSHA2/picosha2.h"
#include "taichi/ir/type_factory.h"

namespace taichi::lang::gfx {
namespace {
using namespace liong::json;
using Kernel = spirv::TaichiKernelAttributes;
using Context = spirv::KernelContextAttributes;
using Task = spirv::TaskAttributes;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::invalid_argument(message);
}

// All supported rows are objects in the ordinary codec. Within each group
// the first occurrence is written inline; an integer recalls an earlier row.
// Group order is significant only for args/returns sharing ABI elements.
class RowEncoder {
 public:
  void encode(JsonValue &kernel, size_t index) {
    // The complete ABI and dispatch contract must match. Only kernel and
    // task names are per entry. Index before row packing so a first inline
    // row and a later dictionary reference compare equal.
    auto &tasks = kernel["tasks_attribs"].arr.inner;
    std::string name;
    name.swap(kernel["name"].str);
    std::vector<std::string> task_names(tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i)
      task_names[i].swap(tasks[i]["name"].str);
    const auto bytes = print(kernel);
    auto [it, added] = templates_.try_emplace(
        picosha2::hash256_hex_string(bytes.begin(), bytes.end()), index);
    if (!added) {
      kernel = JsonValue(JsonObject{});
      kernel.obj.inner.emplace("row_storage", JsonValue(2));
      kernel.obj.inner.emplace("kernel_template", JsonValue(it->second));
      kernel.obj.inner.emplace("name", JsonValue(std::move(name)));
      JsonArray names;
      for (auto &task : task_names)
        names.inner.emplace_back(JsonObject{{"name", JsonValue(std::move(task))}});
      kernel.obj.inner.emplace("tasks_attribs", JsonValue(std::move(names)));
      return;
    }
    kernel["name"].str.swap(name);
    for (size_t i = 0; i < tasks.size(); ++i)
      tasks[i]["name"].str.swap(task_names[i]);

    auto &ctx = kernel["ctx_attribs"];
    for (auto key : {"arg_attribs_vec_", "ret_attribs_vec_", "arr_access",
                     "grad_arr_access"})
      encode_rows(ctx[key], key);
    for (auto key : {"args_type_", "rets_type_"})
      if (!ctx[key].is_null())
        encode_rows(ctx[key]["content"]["elements_"], "abi_elements");
    for (auto &task : kernel["tasks_attribs"].arr.inner)
      for (auto key :
           {"buffer_binds", "texture_binds", "acceleration_structure_binds"})
        encode_rows(task[key], key);
    kernel.obj.inner.emplace("row_storage", JsonValue(1));
  }

 private:
  void encode_rows(JsonValue &rows, const char *group) {
    auto &index = indices_[group];
    for (auto &row : rows.arr.inner) {
      auto [it, added] = index.try_emplace(print(row), index.size());
      if (!added)
        row = JsonValue(it->second);
    }
  }

  std::unordered_map<std::string, std::unordered_map<std::string, size_t>>
      indices_;
  std::unordered_map<std::string, size_t> templates_;
};

// Consume each source array before the ordinary kernel/task serde visits it.
// The result and the short-lived dictionary contain typed rows, so repeated
// types aren't reparsed and the reader never retains a package-sized JSON tree.
template <typename T>
std::vector<T> read_rows(JsonValue &rows, std::vector<T> &dictionary) {
  require(rows.is_arr(), "Invalid GFX metadata row array");
  std::vector<T> result;
  result.reserve(rows.size());
  for (const auto &row : rows.elems()) {
    if (row.is_obj()) {
      T value{};
      deserialize(row, value, true);
      dictionary.push_back(value);
      result.emplace_back(std::move(value));
    } else {
      require(row.ty == L_JSON_INT && row.num_int >= 0 &&
                  uint64_t(row.num_int) < dictionary.size(),
              "Invalid GFX metadata row reference");
      result.push_back(dictionary[size_t(row.num_int)]);
    }
  }
  rows.arr.inner.clear();
  return result;
}
}  // namespace

class AotMetadataRowReader {
 public:
  void read(JsonValue &kernel, std::vector<Kernel> &kernels) {
    auto &out = kernels.back();
    auto &marker = kernel["row_storage"];
    if (marker.ty == L_JSON_INT && marker.num_int == 2) {
      const auto &ref = kernel["kernel_template"];
      const auto &tasks = kernel["tasks_attribs"];
      require(kernel.obj.inner.size() == 4 && kernel["name"].is_str() &&
                  ref.ty == L_JSON_INT && ref.num_int >= 0 &&
                  uint64_t(ref.num_int) < originals_.size() &&
                  originals_[size_t(ref.num_int)] && tasks.is_arr(),
              "Invalid GFX kernel template reference");
      const auto &base = kernels[size_t(ref.num_int)];
      require(tasks.size() == base.tasks_attribs.size(),
              "Invalid GFX kernel template task count");
      out = base;
      out.name = kernel["name"].str;
      for (size_t i = 0; i < tasks.size(); ++i) {
        const auto &task = tasks.arr.inner[i];
        require(task.is_obj() && task.obj.inner.size() == 1 &&
                    task["name"].is_str(),
                "Invalid GFX kernel template task");
        out.tasks_attribs[i].name = task["name"].str;
      }
      originals_.push_back(false);
      return;
    }
    originals_.push_back(true);
    require(marker.ty == L_JSON_INT && marker.num_int == 1 &&
                !kernel.obj.inner.count("kernel_template"),
            "Unsupported GFX kernel row storage");
    auto &ctx = kernel["ctx_attribs"];
    auto args = read_rows(ctx["arg_attribs_vec_"], args_);
    auto rets = read_rows(ctx["ret_attribs_vec_"], rets_);
    auto access = read_rows(ctx["arr_access"], access_);
    auto grad = read_rows(ctx["grad_arr_access"], grad_access_);
    const auto *arg_type = read_type(ctx["args_type_"]);
    const auto *ret_type = read_type(ctx["rets_type_"]);
    auto tasks = std::move(kernel["tasks_attribs"]);
    kernel["tasks_attribs"] = JsonValue(JsonArray{});
    require(tasks.is_arr(), "Invalid GFX kernel task array");
    deserialize(kernel, out);
    auto &decoded = out.ctx_attribs;
    decoded.arg_attribs_vec_ = std::move(args);
    decoded.ret_attribs_vec_ = std::move(rets);
    decoded.arr_access = std::move(access);
    decoded.grad_arr_access = std::move(grad);
    decoded.args_type_ = arg_type;
    decoded.rets_type_ = ret_type;
    out.tasks_attribs.reserve(tasks.size());
    for (auto &task : tasks.arr.inner) {
      auto buffers = read_rows(task["buffer_binds"], buffers_);
      auto textures = read_rows(task["texture_binds"], textures_);
      auto acceleration =
          read_rows(task["acceleration_structure_binds"], acceleration_);
      auto &decoded_task = out.tasks_attribs.emplace_back();
      deserialize(task, decoded_task);
      decoded_task.buffer_binds = std::move(buffers);
      decoded_task.texture_binds = std::move(textures);
      decoded_task.acceleration_structure_binds = std::move(acceleration);
    }
  }

 private:
  const StructType *read_type(JsonValue &type) {
    if (type.is_null())
      return nullptr;
    const auto &kind = type["type_kind"];
    require(kind.ty == L_JSON_INT && kind.num_int == int(TypeKind::Struct),
            "Invalid GFX kernel argument struct type");
    auto &content = type["content"];
    auto elements = read_rows(content["elements_"], elements_);
    const auto *result =
        TypeFactory::get_instance()
            .get_struct_type(
                elements, static_cast<const std::string &>(content["layout_"]))
            ->as<StructType>();
    type = JsonValue(nullptr);
    return result;
  }
  std::vector<bool> originals_;
  decltype(Context::arg_attribs_vec_) args_;
  decltype(Context::ret_attribs_vec_) rets_;
  decltype(Context::arr_access) access_, grad_access_;
  std::vector<AbstractDictionaryMember> elements_;
  decltype(Task::buffer_binds) buffers_;
  decltype(Task::texture_binds) textures_;
  decltype(Task::acceleration_structure_binds) acceleration_;
};

void write_kernel_row_metadata(std::ostream &out, TaichiAotData &&artifact) {
  auto kernels = std::move(artifact.kernels);
  auto header = serialize(artifact);
  header.obj.inner.erase("kernels");
  header.obj.inner.emplace("source_metadata_version",
                           JsonValue(artifact.metadata_version));
  header["metadata_version"] = JsonValue(kRowStorageVersion);
  // Many entry-specific roots link exactly the same ordered set of
  // fragments. Preserve the root name, including for per-task overrides.
  std::unordered_map<std::string, size_t> links;
  auto &functions = header["shader_functions"].arr.inner;
  for (size_t i = 0; i < functions.size(); ++i) {
    auto &refs = functions[i]["value"];
    auto [it, added] = links.try_emplace(print(refs), i);
    if (!added)
      refs = JsonValue(it->second);
  }
  auto prefix = print(header);
  prefix.pop_back();  // Continue this object with the streamed kernel array.
  out << prefix << ",\"kernels\":[";
  RowEncoder rows;
  for (size_t i = 0; i < kernels.size(); ++i) {
    auto value = serialize(kernels[i]);
    rows.encode(value, i);
    if (i)
      out << ',';
    out << print(value);
  }
  out << "]}";
}

void read_kernel_metadata(const char *begin,
                          const char *end,
                          TaichiAotData &out,
                          bool allow_row_storage) {
  std::vector<Kernel> kernels;
  AotMetadataRowReader rows;
  size_t packed_count = 0;
  const StreamedArrayField field{"kernels",
                                 [&] {
                                   kernels.clear();
                                   rows = {};
                                   packed_count = 0;
                                 },
                                 [&](JsonValue &value) {
                                   auto &kernel = kernels.emplace_back();
                                   if (value.obj.inner.count("row_storage")) {
                                     require(allow_row_storage,
                                             "Row storage requires Vulkan");
                                     require(packed_count + 1 == kernels.size(),
                                             "Mixed GFX kernel row storage");
                                     rows.read(value, kernels);
                                     ++packed_count;
                                   } else {
                                     deserialize(value, kernel);
                                   }
                                 }};
  auto json = parse_complete(begin, end, field);
  const auto source = json.obj.inner.find("source_metadata_version");
  std::vector<std::pair<std::string, std::string>> links;
  if (source != json.obj.inner.end() || packed_count ||
      (json.obj.inner.count("metadata_version") &&
       json["metadata_version"].num_int == kRowStorageVersion)) {
    require(allow_row_storage && source != json.obj.inner.end() &&
                source->second.ty == L_JSON_INT &&
                source->second.num_int >= 17 &&
                source->second.num_int <= TaichiAotData::kMetadataVersion &&
                json["metadata_version"].ty == L_JSON_INT &&
                json["metadata_version"].num_int == kRowStorageVersion &&
                json["kernels"].is_arr() && packed_count == kernels.size(),
            "Invalid GFX kernel row envelope");
    json["metadata_version"] = source->second;
    auto &functions = json["shader_functions"];
    require(functions.is_arr(), "Invalid GFX shader link table");
    std::unordered_set<std::string> names;
    for (size_t i = 0; i < functions.size(); ++i) {
      auto &row = functions.arr.inner[i];
      require(row.is_obj() && row.obj.inner.size() == 2 &&
                  row["key"].is_str() && names.insert(row["key"].str).second,
              "Invalid or duplicate GFX shader link");
      auto &ref = row["value"];
      if (ref.is_arr())
        continue;
      require(ref.ty == L_JSON_INT && ref.num_int >= 0 &&
                  uint64_t(ref.num_int) < i,
              "Invalid GFX shader link reference");
      const auto &base = functions.arr.inner[size_t(ref.num_int)];
      require(base["value"].is_arr() &&
                  base["value"].size() > 0,
              "Invalid GFX shader link template");
      links.emplace_back(row["key"].str, base["key"].str);
      ref = JsonValue(JsonArray{});
    }
  }
  deserialize(json, out);
  for (const auto &[name, base] : links) {
    auto &refs = out.shader_functions.at(name);
    require(refs.empty(), "Duplicate GFX shader link");
    refs = out.shader_functions.at(base);
  }
  out.kernels = std::move(kernels);
  for (const auto &[name, value] : json.fields()) {
    if (name == "device_range_dispatch")
      aot::decode_device_range_dispatch(value, out.device_range_dispatch);
  }
}
}  // namespace taichi::lang::gfx
