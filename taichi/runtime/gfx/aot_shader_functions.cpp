#include "taichi/runtime/gfx/aot_shader_functions.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>

#include "spirv-tools/libspirv.hpp"

#include "external/PicoSHA2/picosha2.h"
#include "spirv/unified1/spirv.hpp"
#include "taichi/codegen/spirv/spirv_codegen.h"
#include "taichi/common/miniz.h"

namespace taichi::lang::gfx {
namespace {
struct SharedBody {
  size_t uses{0};
  std::string digest;
  std::string anchor_digest;
  std::string_view base;
  size_t relocation_bytes{0};
};
using BodyMap = std::unordered_map<std::string_view, SharedBody>;

struct Region {
  size_t offset;
  std::string_view bytes;
  SharedBody *body;
  bool fragment{false};

  bool shared() const {
    const size_t duplicates = 1 + 1023 / bytes.size();
    return !body->base.empty() || !body->anchor_digest.empty() ||
           body->uses - 1 >= duplicates;
  }
};

std::string_view as_bytes(const std::vector<uint32_t> &words) {
  return {reinterpret_cast<const char *>(words.data()), words.size() * 4};
}

std::vector<uint32_t> word_differences(std::string_view bytes,
                                       std::string_view base) {
  const auto *words = reinterpret_cast<const uint32_t *>(bytes.data());
  const auto *anchor = reinterpret_cast<const uint32_t *>(base.data());
  std::vector<uint32_t> result(bytes.size() / 4);
  for (size_t i = 0; i < result.size(); ++i)
    result[i] = words[i] - anchor[i];
  return result;
}

std::string sparse_differences(const std::vector<uint32_t> &words) {
  std::string result((words.size() + 7) / 8, '\0');
  for (size_t i = 0; i < words.size(); ++i) {
    if (words[i]) {
      result[i / 8] |= static_cast<char>(1u << (i % 8));
      result.append(reinterpret_cast<const char *>(&words[i]), sizeof(uint32_t));
    }
  }
  return result;
}

size_t deflated_size(std::string_view bytes, std::vector<uint8_t> &scratch) {
  auto capacity = mz_compressBound(static_cast<mz_ulong>(bytes.size()));
  scratch.resize(capacity);
  const auto *data = reinterpret_cast<const unsigned char *>(bytes.data());
  TI_ERROR_IF(
      mz_compress2(scratch.data(), &capacity, data, bytes.size(), 1) != MZ_OK,
      "Cannot size Vulkan shader function");
  return capacity;
}

// Functions emitted into different SPIR-V modules often have identical
// instructions with different local IDs. The root still owns its ABI and
// declarations. Unsigned subtraction also preserves differing literal words.
void select_function_bases(BodyMap &bodies) {
  using Candidate = std::pair<const std::string_view, SharedBody>;
  std::map<std::pair<size_t, uint64_t>, std::vector<Candidate *>> groups;
  for (auto &entry : bodies) {
    const auto bytes = entry.first;
    if (bytes.size() < 4096 ||
        bytes.size() > std::numeric_limits<mz_ulong>::max() / 2)
      continue;
    const auto *words = reinterpret_cast<const uint32_t *>(bytes.data());
    uint64_t shape = 14695981039346656037ull;
    for (size_t i = 0; i < bytes.size() / 4; i += words[i] >> 16)
      shape = (shape ^ words[i]) * 1099511628211ull;
    groups[{bytes.size(), shape}].push_back(&entry);
  }
  std::vector<uint8_t> scratch;
  for (auto &[_, group] : groups) {
    if (group.size() < 2)
      continue;
    auto *anchor = *std::min_element(group.begin(), group.end(),
                                     [](const auto *a, const auto *b) {
                                       if (a->second.uses != b->second.uses)
                                         return a->second.uses > b->second.uses;
                                       return a->first < b->first;
                                     });
    for (auto *candidate : group) {
      if (candidate == anchor)
        continue;
      const auto differences =
          word_differences(candidate->first, anchor->first);
      auto residual = deflated_size(as_bytes(differences), scratch);
      size_t relocation_bytes = 0;
      const auto sparse = sparse_differences(differences);
      if (sparse.size() < candidate->first.size()) {
        const size_t sparse_cost = deflated_size(sparse, scratch) + 32;
        if (sparse_cost < residual) {
          residual = sparse_cost;
          relocation_bytes = sparse.size();
        }
      }
      // Include both member headers, extra references and the base reference.
      // When exact duplicates already share one body, count its bytes once.
      if (deflated_size(candidate->first, scratch) <=
          residual + 768 + 128 * candidate->second.uses)
        continue;
      candidate->second.base = anchor->first;
      candidate->second.relocation_bytes = relocation_bytes;
      if (anchor->second.anchor_digest.empty())
        anchor->second.anchor_digest = picosha2::hash256_hex_string(
            anchor->first.begin(), anchor->first.end());
    }
  }
}

// Cut only the gaps between already shared whole functions. Boundaries use
// recent opcodes and instruction lengths, so a changed local ID or an edit
// earlier in a shader does not shift every later fragment.
void collect_fragments(std::string_view shader,
                       size_t begin,
                       size_t end,
                       BodyMap &bodies,
                       std::vector<Region> &regions) {
  constexpr size_t min_bytes = 4096;
  if (end - begin < min_bytes)
    return;
  auto emit = [&](size_t stop) {
    if (stop - begin >= min_bytes) {
      const auto bytes = shader.substr(begin, stop - begin);
      auto &body = bodies[bytes];
      ++body.uses;
      regions.push_back({begin, bytes, &body, true});
    }
    begin = stop;
  };
  const auto *words = reinterpret_cast<const uint32_t *>(shader.data());
  uint64_t rolling = 0;
  for (size_t pos = begin; pos < end;) {
    const uint32_t header = words[pos / 4];
    const uint32_t opcode = header & 0xffff;
    if (opcode == spv::OpFunction)
      emit(pos);
    uint64_t mixed = header * 0x9e3779b97f4a7c15ull;
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ull;
    rolling = (rolling << 1) + (mixed ^ (mixed >> 27));
    pos += size_t(header >> 16) * 4;
    if (opcode == spv::OpFunctionEnd || pos - begin >= 32768 ||
        (pos - begin >= min_bytes && (rolling & 511) == 0))
      emit(pos);
  }
  emit(end);
}

// Small entry points often differ only in a late OpConstant. Share the
// identical declarations, leaving the module header, literals and all
// remaining instructions in their original order. Large declarations are
// already handled by collect_fragments().
class DeclarationPrefixes {
 public:
  void observe(std::string_view declarations) {
    if (declarations.size() < kMinimum || declarations.size() >= 4096)
      return;
    auto &group = groups_[declarations.substr(0, kMinimum)];
    if (++group.uses == 1) {
      group.prefix = declarations;
      return;
    }
    const auto *words =
        reinterpret_cast<const uint32_t *>(group.prefix.data());
    const auto end = std::mismatch(group.prefix.begin(), group.prefix.end(),
                                   declarations.begin(), declarations.end())
                         .first;
    const size_t common = end - group.prefix.begin();
    size_t offset = 0;
    while (offset < common) {
      const size_t next = offset + (words[offset / 4] >> 16) * 4;
      if (next > common)
        break;
      offset = next;
    }
    group.prefix = group.prefix.substr(0, offset);
  }

  void collect(std::string_view shader,
               BodyMap &fragments,
               std::vector<Region> &regions) const {
    constexpr size_t start = 5 * sizeof(uint32_t);
    const auto found = groups_.find(shader.substr(start, kMinimum));
    if (found == groups_.end() || found->second.uses < 4)
      return;
    const auto prefix = found->second.prefix;
    if (prefix.size() < kMinimum || shader.substr(start, prefix.size()) != prefix)
      return;
    auto &body = fragments[prefix];
    ++body.uses;
    regions.push_back({start, prefix, &body, true});
  }

 private:
  static constexpr size_t kMinimum = 1024;
  struct Group {
    size_t uses = 0;
    std::string_view prefix;
  };
  std::unordered_map<std::string_view, Group> groups_;
};

void write_bytes(const std::filesystem::path &path, std::string_view bytes) {
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.write(bytes.data(), bytes.size());
  out.close();
}
}  // namespace

uint32_t write_aot_shaders(const std::string &directory,
                           const StoredShaders &shaders,
                           bool share_functions,
                           bool share_declarations,
                           ShaderFunctionRefs &result) {
  std::filesystem::path base(directory);
  BodyMap bodies;
  DeclarationPrefixes declarations;
  std::unordered_map<std::string_view, std::vector<Region>> functions;
  if (!share_functions) {
    for (const auto &[bytes, name] : shaders)
      write_bytes(base / (name + ".spv"), bytes);
    return 0;
  }
  for (const auto &[bytes, name] : shaders) {
    auto &regions = functions[name];
    TI_ERROR_IF(bytes.size() < 5 * sizeof(uint32_t) ||
                    bytes.size() % sizeof(uint32_t),
                "Invalid SPIR-V module length in {}", name);
    const auto *words = reinterpret_cast<const uint32_t *>(bytes.data());
    const size_t size = bytes.size() / sizeof(uint32_t);
    size_t start = 0;
    bool first_function = share_declarations;
    for (size_t i = 5; i < size;) {
      const size_t count = words[i] >> 16;
      const uint32_t op = words[i] & 0xffff;
      TI_ERROR_IF(!count || count > size - i,
                  "Invalid SPIR-V instruction in {}", name);
      if (op == spv::OpFunction) {
        if (first_function) {
          declarations.observe(bytes.substr(5 * 4, (i - 5) * 4));
          first_function = false;
        }
        start = i;
      } else if (op == spv::OpFunctionEnd) {
        TI_ERROR_IF(!start, "Unmatched SPIR-V function end in {}", name);
        const auto body = bytes.substr(start * 4, (i + count - start) * 4);
        // A separate ZIP entry, digest and references outweigh tiny bodies.
        if (body.size() >= 256) {
          auto &shared = bodies[body];
          ++shared.uses;
          regions.push_back({start * 4, body, &shared});
        }
        start = 0;
      }
      i += count;
    }
  }

  select_function_bases(bodies);
  BodyMap fragments;
  for (const auto &[bytes, name] : shaders) {
    auto &regions = functions.at(name);
    std::vector<Region> retained;
    if (share_declarations)
      declarations.collect(bytes, fragments, retained);
    size_t cursor = 5 * sizeof(uint32_t);
    if (!retained.empty())
      cursor += retained.front().bytes.size();
    for (const auto &region : regions) {
      if (region.shared()) {
        collect_fragments(bytes, cursor, region.offset, fragments, retained);
        retained.push_back(region);
        cursor = region.offset + region.bytes.size();
      }
    }
    collect_fragments(bytes, cursor, bytes.size(), fragments, retained);
    regions.swap(retained);
  }
  select_function_bases(fragments);
  uint32_t version = 0;
  bool created_data_dir = false;
  for (const auto &[bytes, name] : shaders) {
    size_t last = 0;
    std::vector<AotShaderFunction> refs;
    std::ofstream root;
    for (const auto &func : functions[name]) {
      auto &shared = *func.body;
      if (!func.shared())
        continue;
      const uint32_t function_version = shared.base.empty() ? 21 : 22;
      version = std::max(version, func.fragment ? 23u : function_version);
      if (refs.empty()) {
        root.exceptions(std::ios::failbit | std::ios::badbit);
        root.open(base / (name + ".spvroot"), std::ios::binary);
      }
      root.write(bytes.data() + last, func.offset - last);
      const bool local_relocation = shared.uses == 1 && !shared.base.empty();
      if (shared.digest.empty()) {
        std::vector<uint32_t> differences;
        std::string sparse;
        auto payload = func.bytes;
        if (!shared.base.empty()) {
          differences = word_differences(func.bytes, shared.base);
          payload = as_bytes(differences);
          if (shared.relocation_bytes) {
            sparse = sparse_differences(differences);
            payload = sparse;
          }
        }
        shared.digest =
            shared.anchor_digest.empty()
                ? picosha2::hash256_hex_string(payload.begin(), payload.end())
                : shared.anchor_digest;
        if (local_relocation) {
          root.write(payload.data(), payload.size());
          const uint32_t zero = 0;
          root.write(reinterpret_cast<const char *>(&zero), (4 - payload.size() % 4) % 4);
        } else {
          if (!created_data_dir) {
            std::filesystem::create_directories(base / "data");
            created_data_dir = true;
          }
          write_bytes(base / "data" / (shared.digest + ".bin"), payload);
        }
      }
      last = func.offset + func.bytes.size();
      if (local_relocation || shared.relocation_bytes)
        version = std::max(version, 24u);
      refs.push_back({func.offset / 4, func.bytes.size() / 4, shared.digest,
                      shared.base.empty() ? ""
                                          : (func.fragment ? fragments : bodies)
                                                .at(shared.base)
                                                .anchor_digest,
                      shared.relocation_bytes, local_relocation});
    }
    if (refs.empty()) {
      write_bytes(base / (name + ".spv"), bytes);
    } else {
      root.write(bytes.data() + last, bytes.size() - last);
      root.close();
      result.emplace(name, std::move(refs));
    }
  }
  return version;
}

namespace {
using Words = std::vector<uint32_t>;

// A cached OpName binds a lexical definition to the final optimized ID.
// It is producer metadata and must not affect delivery or shader sharing.
std::string_view value_symbol(const uint32_t *words, size_t size) {
  if (size < 3 || (words[0] & 0xffff) != spv::OpName)
    return {};
  std::string_view name(reinterpret_cast<const char *>(words + 2),
                        (size - 2) * sizeof(uint32_t));
  if (name.rfind("$ti.value.", 0) != 0)
    return {};
  return name.substr(0, name.find('\0'));
}

struct ValueBody {
  uint32_t symbol{}, result{}, signature{};
  size_t begin{}, end{};
  std::set<uint32_t> definitions;
  std::vector<size_t> operands;
};

struct ValueShader {
  uint32_t entry{}, glsl{};
  size_t offset{5}, first_function{};
  const ValueShaders *requested{};
  ValueBody *inside{};
  std::map<uint32_t, std::string> selected;
  std::set<uint32_t> called;
  std::vector<ValueBody> bodies;
  std::map<Words, uint32_t> scalars;
  std::map<uint32_t, Words> constants;
  std::set<uint32_t> decorated, other_uses;
  std::vector<size_t> literal_offsets;

  static spv_result_t visit(void *data, const spv_parsed_instruction_t *op) {
    auto &f = *static_cast<ValueShader *>(data);
    const auto *w = op->words;
    const auto id = op->result_id;
    switch (op->opcode) {
      case spv::OpName:
        if (f.requested) {
          auto name = value_symbol(w, op->num_words);
          if (!name.empty() && f.requested->count(std::string(name)))
            f.selected.emplace(w[1], name);
        }
        break;
      case spv::OpExtInstImport: {
        // The import ID is module-local. Reuse only the same standard
        // instruction set already admitted by the destination shader.
        constexpr char name[] = "GLSL.std.450";
        if (op->num_words == 2 + (sizeof(name) + 3) / 4 &&
            std::memcmp(w + 2, name, sizeof(name)) == 0)
          f.glsl = id;
        break;
      }
      case spv::OpEntryPoint:
        if (f.entry)
          return SPV_REQUESTED_TERMINATION;
        f.entry = w[2];
        break;
      case spv::OpTypeInt:
      case spv::OpTypeFloat:
      case spv::OpTypeBool: {
        Words key(w, w + op->num_words);
        key[1] = 0;
        f.scalars.emplace(std::move(key), id);
        break;
      }
      case spv::OpConstant:
      case spv::OpConstantTrue:
      case spv::OpConstantFalse:
        f.constants.emplace(id, Words(w, w + op->num_words));
        f.literal_offsets.push_back(f.offset);
        break;
      case spv::OpDecorate:
        f.decorated.insert(w[1]);
        break;
      case spv::OpGroupDecorate:
      case spv::OpGroupMemberDecorate:
        return SPV_REQUESTED_TERMINATION;
      case spv::OpFunction:
        if (!f.first_function)
          f.first_function = f.offset;
        if (id != f.entry && (!f.requested || f.selected.count(id))) {
          f.bodies.emplace_back();
          f.inside = &f.bodies.back();
          f.inside->begin = f.offset;
          f.inside->symbol = id;
          f.inside->result = op->type_id;
          f.inside->signature = w[4];
        }
        break;
      case spv::OpFunctionCall:
        if (f.inside)
          return SPV_REQUESTED_TERMINATION;
        f.called.insert(w[3]);
        break;
      case spv::OpFunctionEnd:
        if (f.inside)
          f.inside->end = f.offset + op->num_words;
        f.inside = nullptr;
        break;
    }
    if (f.inside && id)
      f.inside->definitions.insert(id);
    // Only relocate operands identified as IDs by the SPIR-V grammar.
    for (uint16_t i = 0; i < op->num_operands; ++i) {
      const auto &operand = op->operands[i];
      if (operand.type < SPV_OPERAND_TYPE_ID ||
          operand.type > SPV_OPERAND_TYPE_SCOPE_ID)
        continue;
      if (operand.num_words != 1)
        return SPV_ERROR_INVALID_BINARY;
      if (f.inside)
        f.inside->operands.push_back(f.offset + operand.offset);
      else if (operand.type != SPV_OPERAND_TYPE_RESULT_ID)
        f.other_uses.insert(w[operand.offset]);
    }
    f.offset += op->num_words;
    return SPV_SUCCESS;
  }

  bool read(const Words &words, spv_context context) {
    if (spvBinaryParse(context, this, words.data(), words.size(), nullptr,
                       visit, nullptr) != SPV_SUCCESS ||
        !entry || inside || (!requested && bodies.size() != 1))
      return false;
    for (const auto &body : bodies) {
      if (!body.end || !called.count(body.symbol))
        return false;
      for (auto id : body.definitions)
        if (decorated.count(id))
          return false;
    }
    return true;
  }
};

// All replacements in a task share one ID namespace and constant pool.
// Only the selected function bodies can surrender their private IDs.
struct ValueLink {
  ValueShader original;
  std::map<Words, uint32_t> literals;
  Words added;
  uint32_t next;

  bool replace(const ValueShader &source_module, const Words &source,
               const ValueBody &old, Words &body) {
    const auto &leaf = source_module.bodies.front();
    std::map<uint32_t, uint32_t> ids{{leaf.symbol, old.symbol},
                                     {leaf.result, old.result},
                                     {leaf.signature, old.signature}};
    if (source_module.glsl && original.glsl)
      ids.emplace(source_module.glsl, original.glsl);
    for (const auto &[key, id] : source_module.scalars)
      if (auto found = original.scalars.find(key); found != original.scalars.end())
        ids.emplace(id, found->second);

    // Reuse private IDs first. Different caller sizes would otherwise
    // move identical helpers out of the package's shared function pool.
    auto available = old.definitions.begin();
    for (auto id : leaf.definitions)
      if (id != leaf.symbol) {
        if (available != old.definitions.end() && *available == old.symbol)
          ++available;
        ids.emplace(id, available == old.definitions.end() ? next++ : *available++);
      }
    body.assign(source.begin() + leaf.begin, source.begin() + leaf.end);
    for (auto offset : leaf.operands) {
      const auto id = source[offset];
      if (!ids.count(id)) {
        const auto found = source_module.constants.find(id);
        if (found == source_module.constants.end() || source_module.decorated.count(id))
          return false;  // An import, resource or unproven global.
        auto constant = found->second;
        if (!ids.count(constant[1]))
          return false;
        constant[1] = ids.at(constant[1]);
        constant[2] = 0;
        const auto [literal, fresh] = literals.try_emplace(constant, next);
        ids[id] = literal->second;
        if (fresh) {
          constant[2] = next++;
          added.insert(added.end(), constant.begin(), constant.end());
        } else {
          original.other_uses.insert(literal->second);
        }
      }
      body[offset - leaf.begin] = ids.at(id);
    }
    return true;
  }
};

bool link_task(Words &shader, const ValueShaders &sources,
               std::map<std::string, ValueShader> &parsed,
               std::set<std::string> &linked) {
  if (shader.size() < 5)
    return false;
  const auto env = shader[1] >= 0x10600 ? SPV_ENV_VULKAN_1_3
                   : shader[1] >= 0x10500 ? SPV_ENV_VULKAN_1_2
                   : shader[1] >= 0x10400 ? SPV_ENV_VULKAN_1_1_SPIRV_1_4
                   : shader[1] >= 0x10300 ? SPV_ENV_VULKAN_1_1
                                          : SPV_ENV_VULKAN_1_0;
  spvtools::Context context(env);
  ValueLink link;
  auto &old = link.original;
  old.requested = &sources;
  if (!old.read(shader, context.CContext()))
    return false;
  if (old.bodies.empty())
    return true;
  link.next = shader[3];
  for (const auto &[id, words] : old.constants) {
    if (old.decorated.count(id))
      continue;
    auto key = words;
    key[2] = 0;
    link.literals.emplace(std::move(key), id);
  }
  std::vector<Words> replacements(old.bodies.size());
  for (size_t i = 0; i < old.bodies.size(); ++i) {
    const auto &body = old.bodies[i];
    const auto &name = old.selected.at(body.symbol);
    const auto &source = *sources.at(name);
    auto [it, fresh] = parsed.try_emplace(name);
    if (source.size() < 5 || source[1] != shader[1] ||
        (fresh && !it->second.read(source, context.CContext())) ||
        !link.replace(it->second, source, body, replacements[i]))
      return false;
    linked.insert(name);
  }
  // Drop literals used only by the replaced body. Keep every reference
  // from the entry, annotations and composite initializers intact.
  Words output;
  output.reserve(shader.size() + link.added.size());
  size_t start = 0;
  for (auto offset : old.literal_offsets) {
    if (offset >= old.first_function)
      return false;
    const auto id = shader[offset + 2];
    if (!old.other_uses.count(id)) {
      output.insert(output.end(), shader.begin() + start, shader.begin() + offset);
      start = offset + old.constants.at(id).size();
    }
  }
  output.insert(output.end(), shader.begin() + start, shader.begin() + old.first_function);
  output.insert(output.end(), link.added.begin(), link.added.end());
  start = old.first_function;
  for (size_t i = 0; i < old.bodies.size(); ++i) {
    const auto &body = old.bodies[i];
    output.insert(output.end(), shader.begin() + start, shader.begin() + body.begin);
    output.insert(output.end(), replacements[i].begin(), replacements[i].end());
    start = body.end;
  }
  output.insert(output.end(), shader.begin() + start, shader.end());
  output[3] = link.next;
  spirv::finalize_aot_function_layout(output, env);
  if (!spvtools::SpirvTools(env).Validate(output))
    return false;
  shader.swap(output);
  return true;
}

}  // namespace

bool relink_aot_value_functions(std::vector<Words> &tasks,
                                const ValueShaders &sources) {
  std::map<std::string, ValueShader> parsed;
  std::set<std::string> linked;
  for (auto &task : tasks)
    if (!link_task(task, sources, parsed, linked))
      return false;
  return !linked.empty() && linked.size() == sources.size();
}

void strip_value_symbols(Words &shader) {
  // Producer names precede types, globals and code. Skip the large tail.
  size_t write = 5, read = 5;
  while (read < shader.size()) {
    const auto op = shader[read] & 0xffff;
    if (op == spv::OpTypeVoid || op == spv::OpFunction)
      break;
    const size_t count = shader[read] >> 16;
    TI_ERROR_IF(!count || count > shader.size() - read, "Invalid SPIR-V instruction");
    if (value_symbol(shader.data() + read, count).empty()) {
      if (write != read)
        std::memmove(shader.data() + write, shader.data() + read, count * sizeof(uint32_t));
      write += count;
    }
    read += count;
  }
  if (write != read)
    shader.erase(shader.begin() + write, shader.begin() + read);
}

}  // namespace taichi::lang::gfx
