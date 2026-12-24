#include "taichi/runtime/llvm/llvm_offline_cache.h"

#include <algorithm>
#include <cstring>
#include <queue>
#include <string_view>

#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_os_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "taichi/analysis/offline_cache_util.h"
#include "taichi/common/cleanup.h"
#include "taichi/common/version.h"
#include "taichi/ir/transforms.h"
#include "taichi/program/kernel.h"
#include "taichi/runtime/llvm/llvm_context.h"
#include "taichi/runtime/llvm/aot_snode_resources.h"
#include "taichi/runtime/llvm/llvm_module_codec.h"
#include "taichi/runtime/llvm/aot_code_units.h"
#include "taichi/runtime/llvm/aot_artifact_integrity.h"
#include "taichi/util/io.h"
#include "taichi/util/lock.h"
#include "taichi/util/offline_cache.h"

namespace taichi::lang {
namespace {

using Format = LlvmOfflineCache::Format;
constexpr char kMetadataFilename[] = "metadata";
constexpr char kMetadataFileLockName[] = "metadata.lock";

static std::string get_llvm_cache_metadata_file_path(const std::string &dir) {
  return taichi::join_path(dir, std::string(kMetadataFilename) + ".tcb");
}

static std::string get_llvm_cache_metadata_json_file_path(
    const std::string &dir) {
  return taichi::join_path(dir, std::string(kMetadataFilename) + ".json");
}

// Each launch refers independently to its ordered ABI, graph effects and
// task templates. In particular, ABI equality says nothing about aliasing,
// access effects, resource ownership or the number and order of tasks.
struct LaunchSignature {
  using Contract = LLVM::KernelCallContract;
  decltype(Contract::args) args;
  decltype(Contract::rets) rets;
  const StructType *args_type{};
  const StructType *ret_type{};
  size_t args_size{};
  size_t ret_size{};

  TI_IO_DEF(args, rets, args_type, ret_type, args_size, ret_size);
};

struct LaunchEntry {
  std::string name;
  uint32_t signature{};
  uint32_t effects{};
  std::vector<std::pair<uint32_t, std::string>> tasks;
  std::vector<int> trees;
  int cuda_max_registers{};
  size_t size{};
  std::time_t created_at{}, last_used_at{};

  TI_IO_DEF(name, signature, effects, tasks, trees, cuda_max_registers, size,
            created_at, last_used_at);
};

struct LaunchTable {
  LlvmOfflineCache::Version version{};
  uint32_t schema{};
  size_t size{};
  decltype(LlvmOfflineCache::fields) fields;
  std::vector<LaunchSignature> signatures;
  std::vector<GraphKernelMetadata> effects;
  std::vector<OffloadedTask> tasks;
  std::vector<LaunchEntry> entries;

  TI_IO_DEF(version, schema, size, fields, signatures, effects, tasks, entries);
};

// Use the actual wire fields for equality. Pointer types are serialized by
// value, and transient compiler state is deliberately absent.
template <typename T>
class LaunchRows {
 public:
  uint32_t intern(T row, std::vector<T> &rows) {
    BinaryOutputSerializer key;
    key.initialize();
    key(row);
    key.finalize();
    std::string bytes(reinterpret_cast<const char *>(key.data.data()), key.head);
    auto [it, added] = index_.try_emplace(std::move(bytes), rows.size());
    if (added)
      rows.emplace_back(std::move(row));
    return it->second;
  }

 private:
  std::unordered_map<std::string, uint32_t> index_;
};

void write_launch_table(const LlvmOfflineCache &data, const std::string &path) {
  LaunchTable table;
  std::copy_n(data.version, 3, table.version);
  table.schema = LLVM::kLaunchTableAotSchemaVersion;
  table.size = data.size;
  table.fields = data.fields;
  LaunchRows<LaunchSignature> signatures;
  LaunchRows<GraphKernelMetadata> effects;
  LaunchRows<OffloadedTask> tasks;
  // Ordinals are assigned by first use in stable symbol order.
  std::map<std::string, const LlvmOfflineCache::KernelCacheData *> ordered;
  for (const auto &[name, kernel] : data.kernels)
    ordered.emplace(name, &kernel);
  for (const auto &[name, source] : ordered) {
    const auto &kernel = *source;
    TI_ERROR_IF(kernel.kernel_key != name, "Inconsistent LLVM kernel name");
    auto &entry = table.entries.emplace_back();
    entry.name = name;
    entry.signature = signatures.intern(
        {kernel.args, kernel.rets, kernel.args_type, kernel.ret_type,
         kernel.args_size, kernel.ret_size}, table.signatures);
    entry.effects = effects.intern(kernel.graph_metadata, table.effects);
    entry.trees = kernel.used_snode_tree_ids;
    entry.cuda_max_registers = kernel.compiled_data.cuda_max_registers;
    entry.size = kernel.size;
    entry.created_at = kernel.created_at;
    entry.last_used_at = kernel.last_used_at;
    for (auto task : kernel.compiled_data.tasks) {
      std::string symbol;
      symbol.swap(task.name);
      entry.tasks.emplace_back(tasks.intern(std::move(task), table.tasks),
                               std::move(symbol));
    }
  }
  write_to_binary_file(table, path);
}

}  // namespace

// Own the decoded tables for the lifetime of the reader. The entry vector
// never moves after indexing. Only requested launches own a mutable copy.
struct LlvmLaunchIndex {
  using Kernel = LlvmOfflineCache::KernelCacheData;
  struct Slot {
    const LaunchEntry *entry;
    std::unique_ptr<Kernel> kernel;
  };
  LaunchTable table;
  std::unordered_map<std::string_view, Slot> slots;

  bool read(const std::vector<uint8_t> &bytes) {
    constexpr size_t offset = sizeof(size_t) + sizeof(LlvmOfflineCache::Version);
    if (bytes.size() < offset + sizeof(uint32_t))
      return false;
    uint32_t schema;
    std::memcpy(&schema, bytes.data() + offset, sizeof(schema));
    if (schema != LLVM::kLaunchTableAotSchemaVersion ||
        !read_from_binary(table, bytes.data(), bytes.size()) ||
        table.version[0] != TI_VERSION_MAJOR ||
        table.version[1] != TI_VERSION_MINOR ||
        table.version[2] != TI_VERSION_PATCH)
      return false;
    slots.reserve(table.entries.size());
    for (const auto &entry : table.entries) {
      if (entry.signature >= table.signatures.size() ||
          entry.effects >= table.effects.size() || entry.name.empty() ||
          entry.name.find('\0') != std::string::npos ||
          !slots.emplace(entry.name, Slot{&entry, nullptr}).second)
        return false;
      for (const auto &[index, name] : entry.tasks) {
        if (index >= table.tasks.size() || !table.tasks[index].name.empty() ||
            name.empty() || name.find('\0') != std::string::npos)
          return false;
      }
    }
    return true;
  }

  std::vector<OffloadedTask> tasks(const LaunchEntry &entry) const {
    std::vector<OffloadedTask> result;
    result.reserve(entry.tasks.size());
    for (const auto &[index, name] : entry.tasks)
      result.emplace_back(table.tasks[index]).name = name;
    return result;
  }

  Kernel expand(const LaunchEntry &entry) const {
    Kernel kernel;
    kernel.kernel_key = entry.name;
    kernel.size = entry.size;
    kernel.created_at = entry.created_at;
    kernel.last_used_at = entry.last_used_at;
    kernel.used_snode_tree_ids = entry.trees;
    kernel.graph_metadata = table.effects[entry.effects];
    const auto &signature = table.signatures[entry.signature];
    kernel.args = signature.args;
    kernel.rets = signature.rets;
    kernel.args_type = signature.args_type;
    kernel.ret_type = signature.ret_type;
    kernel.args_size = signature.args_size;
    kernel.ret_size = signature.ret_size;
    auto &compiled = kernel.compiled_data;
    compiled.cuda_max_registers = entry.cuda_max_registers;
    compiled.tasks = tasks(entry);
    return kernel;
  }

  Kernel *lookup(const std::string &key) {
    auto found = slots.find(key);
    if (found == slots.end())
      return nullptr;
    auto &slot = found->second;
    if (!slot.kernel)
      slot.kernel = std::make_unique<Kernel>(expand(*slot.entry));
    return slot.kernel.get();
  }
};

static std::unique_ptr<LlvmLaunchIndex> load_launch_index(
    const std::string &path, bool with_lock) {
  const auto tcb = get_llvm_cache_metadata_file_path(path);
  if (!taichi::path_exists(tcb))
    return nullptr;

  auto load = [&]() -> std::unique_ptr<LlvmLaunchIndex> {
    auto index = std::make_unique<LlvmLaunchIndex>();
    if (!index->read(read_data_from_file(tcb)))
      return nullptr;
    return index;
  };
  if (!with_lock)
    return load();
  const auto lock_path = taichi::join_path(path, kMetadataFileLockName);
  if (!offline_cache::lock_metadata_file(lock_path)) {
    TI_WARN("Offline-cache metadata lock {} is busy. Skipping metadata load from {}.",
            lock_path, path);
    return nullptr;
  }
  auto unlock = offline_cache::make_metadata_unlocker(lock_path);
  return load();
}

std::unique_ptr<LlvmOfflineCacheFileReader> LlvmOfflineCacheFileReader::make(
    const std::string &path,
    LlvmOfflineCache::Format format) {
  auto index = load_launch_index(path, true);
  if (!index)
    return nullptr;
  return std::unique_ptr<LlvmOfflineCacheFileReader>(
      new LlvmOfflineCacheFileReader(io::VirtualDir::from_fs_dir(path),
                                     std::move(index), format));
}

std::unique_ptr<LlvmOfflineCacheFileReader> LlvmOfflineCacheFileReader::make(
    std::shared_ptr<const io::VirtualDir> directory,
    LlvmOfflineCache::Format format) {
  return make(std::move(directory), format, {});
}

std::unique_ptr<LlvmOfflineCacheFileReader> LlvmOfflineCacheFileReader::make(
    std::shared_ptr<const io::VirtualDir> directory,
    LlvmOfflineCache::Format format,
    const std::string &metadata_sha256) {
  std::vector<uint8_t> bytes;
  auto index = std::make_unique<LlvmLaunchIndex>();
  if (!directory || !directory->load_file("metadata.tcb", bytes))
    return nullptr;
  TI_ERROR_IF(!metadata_sha256.empty() &&
                  LLVM::aot_artifact_sha256(llvm::StringRef(
                      reinterpret_cast<const char *>(bytes.data()), bytes.size())) != metadata_sha256,
              "LLVM AOT launch ABI checksum mismatch");
  if (!index->read(bytes))
    return nullptr;
  return std::unique_ptr<LlvmOfflineCacheFileReader>(
      new LlvmOfflineCacheFileReader(std::move(directory), std::move(index),
                                     format));
}

bool LlvmOfflineCacheFileReader::load_meta_data(
    LlvmOfflineCache &data,
    const std::string &cache_file_path,
    bool with_lock) {
  // Only an offline merge needs the entire editable inventory.
  auto index = load_launch_index(cache_file_path, with_lock);
  if (!index)
    return false;
  LlvmOfflineCache decoded;
  std::copy_n(index->table.version, 3, decoded.version);
  decoded.size = index->table.size;
  decoded.fields = std::move(index->table.fields);
  decoded.kernels.reserve(index->table.entries.size());
  for (const auto &entry : index->table.entries)
    decoded.kernels.emplace(entry.name, index->expand(entry));
  data = std::move(decoded);
  return true;
}

LlvmOfflineCacheFileReader::LlvmOfflineCacheFileReader(
    std::shared_ptr<const io::VirtualDir> directory,
    std::unique_ptr<LlvmLaunchIndex> index,
    LlvmOfflineCache::Format format)
    : directory_(std::move(directory)),
      index_(std::move(index)),
      format_(format) {
}

LlvmOfflineCacheFileReader::~LlvmOfflineCacheFileReader() = default;

size_t LlvmOfflineCacheFileReader::get_num_snode_trees() {
  return index_->table.fields.size();
}

std::vector<int> LlvmOfflineCacheFileReader::get_snode_tree_ids() const {
  std::vector<int> ids;
  ids.reserve(index_->table.fields.size());
  for (const auto &[id, field] : index_->table.fields) {
    ids.push_back(id);
  }
  std::sort(ids.begin(), ids.end());
  return ids;
}

bool LlvmOfflineCacheFileReader::get_field_cache(LLVM::SNodeTreeLayout &res,
                                                 int snode_tree_id) {
  auto itr = index_->table.fields.find(snode_tree_id);
  if (itr == index_->table.fields.end()) {
    TI_DEBUG("Cannot find field with snode_tree_id={}", snode_tree_id);
    return false;
  }

  const auto &loaded_field_cache = itr->second;
  res = loaded_field_cache;  // copy assign
  return true;
}

std::unordered_set<int> LlvmOfflineCacheFileReader::get_element_list_tree_ids(
    bool exact) const {
  LLVM::AotElementListTrees result(index_->table.fields, exact);
  for (const auto &[key, slot] : index_->slots) {
    const auto &entry = *slot.entry;
    result.add_kernel(entry.name, entry.trees, entry.tasks, [&](const auto &ref) {
      return std::tie(index_->table.tasks[ref.first], ref.second);
    });
  }
  return std::move(result).take();
}

bool LlvmOfflineCacheFileReader::has_kernel(const std::string &key) const {
  return index_->slots.count(key) != 0;
}

std::vector<OffloadedTask> LlvmOfflineCacheFileReader::kernel_tasks(
    const std::string &key) const {
  return index_->tasks(*index_->slots.at(key).entry);
}

void LlvmOfflineCacheFileReader::release_kernel_metadata(
    const std::string &key) {
  index_->slots.erase(key);
}

const LlvmOfflineCache::KernelCacheData *
LlvmOfflineCacheFileReader::kernel_metadata(const std::string &key) const {
  return index_->lookup(key);
}

bool LlvmOfflineCacheFileReader::take_kernel_cache(
    LlvmOfflineCache::KernelCacheData &res,
    const std::string &key,
    llvm::LLVMContext &llvm_ctx) {
  return take_kernel_cache(res, key, llvm_ctx, false);
}

bool LlvmOfflineCacheFileReader::take_kernel_cache(
    LlvmOfflineCache::KernelCacheData &res,
    const std::string &key,
    llvm::LLVMContext &llvm_ctx,
    bool retain_metadata) {
  auto *metadata_ptr = index_->lookup(key);
  if (!metadata_ptr || failed_kernels_.count(key))
    return false;
  auto &cache = *metadata_ptr;
  auto &compiled = cache.compiled_data;
  if (!validate_task_metadata(key, cache))
    return false;
  if (!compiled.module) {
    std::string reason;
    try {
      compiled.module = load_module(key, llvm_ctx, &reason);
    } catch (const std::runtime_error &error) {
      reason = error.what();
    } catch (const std::string &error) {
      reason = error;
    }
    if (!compiled.module) {
      failed_kernels_.emplace(key, std::move(reason));
      return false;
    }
  }
  for (const auto &task : compiled.tasks) {
    auto *function = compiled.module->getFunction(task.name);
    if (!function || function->isDeclaration()) {
      failed_kernels_.emplace(key,
                              "Missing LLVM task definition: " + task.name);
      compiled.module.reset();
      return false;
    }
  }
  // Clone the contract before moving so allocation failure cannot leave a
  // consumed entry. The retained copy has no context-bound LLVM module.
  auto metadata = retain_metadata ? cache.clone_metadata()
                                  : LlvmOfflineCache::KernelCacheData{};
  res = std::move(cache);
  if (retain_metadata)
    cache = std::move(metadata);
  else
    release_kernel_metadata(key);
  return true;
}

std::map<std::string, std::vector<int>>
LlvmOfflineCacheFileReader::get_kernel_tree_dependencies() const {
  std::map<std::string, std::vector<int>> result;
  for (const auto &[name, slot] : index_->slots)
    result.emplace(slot.entry->name, slot.entry->trees);
  return result;
}

std::string LlvmOfflineCacheFileReader::kernel_failure_reason(
    const std::string &key) const {
  auto failure = failed_kernels_.find(key);
  return failure == failed_kernels_.end() ? "kernel metadata is missing"
                                          : failure->second;
}

bool LlvmOfflineCacheFileReader::validate_task_metadata(
    const std::string &key,
    const LlvmOfflineCache::KernelCacheData &cache) {
  for (const auto &task : cache.compiled_data.tasks) {
    if (task.range_bounds && !task.range_bounds->valid(cache.args_size)) {
      failed_kernels_.emplace(key,
                              "Invalid range bounds for task " + task.name);
      return false;
    }
    if (!task.valid_device_range_dispatch_contract()) {
      failed_kernels_.emplace(
          key, "Invalid device range dispatch contract for task " + task.name);
      return false;
    }
  }
  for (int tree_id : cache.used_snode_tree_ids) {
    if (index_->table.fields.find(tree_id) == index_->table.fields.end()) {
      failed_kernels_.emplace(
          key, fmt::format("Missing SNodeTree {} in kernel metadata", tree_id));
      return false;
    }
  }
  return true;
}

bool LlvmOfflineCacheFileReader::read_kernel_metadata(
    LlvmOfflineCache::KernelCacheData &res,
    const std::string &key) {
  auto it = index_->slots.find(key);
  if (it == index_->slots.end() || failed_kernels_.count(key))
    return false;
  // PTX and cubin transfer a private contract to the executable. Avoid
  // constructing a second mutable copy in the reader just to release it.
  auto metadata = index_->expand(*it->second.entry);
  if (!validate_task_metadata(key, metadata))
    return false;
  res = std::move(metadata);
  return true;
}

bool LlvmOfflineCacheFileReader::get_kernel_cache(
    LlvmOfflineCache::KernelCacheData &res,
    const std::string &key,
    llvm::LLVMContext &llvm_ctx) {
  TI_AUTO_PROF;
  auto *cached = index_->lookup(key);
  if (!cached) {
    TI_DEBUG("Cannot find kernel={}", key);
    return false;
  }

  auto &kernel_data = *cached;
  auto &data = kernel_data.compiled_data;
  if (!data.module) {
    data.module = load_module(key, llvm_ctx);
    if (!data.module) {
      release_kernel_metadata(key);
      return false;  // Must return
    }
  }
  kernel_data.last_used_at = std::time(nullptr);
  res = kernel_data.clone();

  // Verify the `res: LlvmOfflineCache::KernelCacheData`
  const auto &compiled_data = res.compiled_data;
  const auto &tasks = compiled_data.tasks;
  bool verified = true;
  for (const auto &t : tasks) {
    if ((t.range_bounds && !t.range_bounds->valid(res.args_size)) ||
        !t.valid_device_range_dispatch_contract()) {
      verified = false;
    }
    if (compiled_data.module->getFunction(t.name) == nullptr) {
      verified = false;
    }
  }
  return verified;
}

std::unique_ptr<llvm::Module> LlvmOfflineCacheFileReader::load_module(
    const std::string &key,
    llvm::LLVMContext &llvm_ctx,
    std::string *reason) const {
  auto fail = [&](std::string message) -> std::unique_ptr<llvm::Module> {
    TI_DEBUG("{}", message);
    if (reason)
      *reason = std::move(message);
    return nullptr;
  };
  TI_AUTO_PROF;
  if (format_ & (Format::BC | Format::LL)) {
    const bool bitcode = (format_ & Format::BC) != 0;
    const std::string filename =
        key + "." +
        (bitcode ? offline_cache::kLlvmCacheFilenameBCExt
                 : offline_cache::kLlvmCacheFilenameLLExt);
    size_t size = 0;
    if (!directory_->get_file_size(filename, size)) {
      return fail("Missing LLVM payload: " + filename);
    }
    auto buffer =
        llvm::WritableMemoryBuffer::getNewUninitMemBuffer(size, filename);
    if (!buffer)
      throw std::bad_alloc();
    if (directory_->load_file(filename, buffer->getBufferStart(), size) !=
        size) {
      return fail("Failed to read LLVM payload: " + filename);
    }
    auto ret = decode_llvm_module(
        buffer->getMemBufferRef(), llvm_ctx,
        bitcode ? LLVMModuleEncoding::bitcode : LLVMModuleEncoding::assembly);
    if (!ret) {  // File not found or Parse failed
      return fail(fmt::format("Cannot decode {}: {}", filename,
                              llvm::toString(ret.takeError())));
    }
    LLVM::link_code_units(**ret, *directory_);
    // Preserve the bitcode loader's IR verification without its fatal error
    // path; malformed deployment inputs are reported as artifact failures.
    if (bitcode) {
      std::string diagnostic;
      llvm::raw_string_ostream stream(diagnostic);
      if (llvm::verifyModule(**ret, &stream))
        return fail(
            fmt::format("LLVM verifier rejected {}: {}", filename, diagnostic));
    }
    return std::move(*ret);
  }
  TI_ERROR("Unknown LLVM format={}", int(format_));
  return nullptr;
}

void LlvmOfflineCacheFileWriter::dump(
    const std::string &path,
    LlvmOfflineCache::Format format,
    bool merge_with_old,
    std::function<size_t(const std::string &,
                         LlvmOfflineCache::KernelCacheData &)>
        emit_device_artifact,
    std::function<std::unique_ptr<llvm::Module>(
        LlvmOfflineCache::KernelCacheData &)> prepare_module) {
  TI_ERROR_IF(format == Format::CUDAArtifact && (!emit_device_artifact || merge_with_old),
              "CUDA AOT requires an artifact writer without cache merging");
  auto write_llvm_module =
      [](const std::string &filename,
         std::function<void(llvm::raw_os_ostream & os)> writer) {
        std::ofstream os(filename, std::ios::out | std::ios::binary);
        TI_ERROR_IF(!os.is_open(), "File {} open failed", filename);
        llvm::raw_os_ostream llvm_os{os};
        writer(llvm_os);
        return llvm_os.tell();
      };

  using Iter = typename decltype(data_.kernels)::iterator;
  taichi::create_directories(path);
  std::size_t new_kernels_size = 0;   // bytes
  std::vector<Iter> iters_to_erased;  // Kernels which have been saved

  for (auto iter = data_.kernels.begin(); iter != data_.kernels.end(); ++iter) {
    auto &[k, v] = *iter;
    std::size_t size = 0;  // bytes
    std::string filename_prefix = taichi::join_path(path, k);
    {
      // Exporters can supply one private, transformed module at a time. Keep
      // metadata for the final index without retaining every cloned IR body.
      auto release_module = make_cleanup([&] {
        if (prepare_module) {
          v.compiled_data.module.reset();
          v.compiled_data.module_context_owner.reset();
        }
      });
      if (prepare_module)
        v.compiled_data.module = prepare_module(v);
      mangle_offloaded_task_name(k, v.compiled_data);
      auto &data = v.compiled_data;
      auto *mod = data.module.get();
      TI_ASSERT(mod != nullptr);
      if (format == Format::CUDAArtifact) {
        size = emit_device_artifact(filename_prefix, v);
      }
      if (format & Format::LL) {
        std::string filename =
            filename_prefix + "." + offline_cache::kLlvmCacheFilenameLLExt;
        if (!merge_with_old || try_lock_with_file(filename)) {
          size += write_llvm_module(filename, [mod](llvm::raw_os_ostream &os) {
            encode_llvm_module(*mod, os, LLVMModuleEncoding::assembly);
          });
        } else {
          TI_DEBUG("Cache file {} exists", filename);
        }
      }
      if (format & Format::BC) {
        std::string filename =
            filename_prefix + "." + offline_cache::kLlvmCacheFilenameBCExt;
        if (!merge_with_old || try_lock_with_file(filename)) {
          size += write_llvm_module(filename, [mod](llvm::raw_os_ostream &os) {
            encode_llvm_module(*mod, os, LLVMModuleEncoding::bitcode);
          });
        } else {
          TI_DEBUG("Cache file {} exists", filename);
        }
      }
    }

    // Set meta info
    TI_ASSERT(v.created_at);
    TI_ASSERT(v.last_used_at);
    v.size = size;
    new_kernels_size += v.size;

    if (v.size == 0) {  // The kernel cache has been saved
      iters_to_erased.push_back(iter);
    }
  }

  // Erase the kernels which aren't needed to re-saved
  for (auto &iter : iters_to_erased) {
    data_.kernels.erase(iter);
  }

  data_.version[0] = TI_VERSION_MAJOR;
  data_.version[1] = TI_VERSION_MINOR;
  data_.version[2] = TI_VERSION_PATCH;
  data_.size = new_kernels_size;

  {
    // Lock
    // TODO(PGZXB): High overhead (read -> merge -> write). Redesign the
    // metadata file format to reduce overhead.
    std::string lock_path = taichi::join_path(path, kMetadataFileLockName);
    if (!offline_cache::lock_metadata_file(lock_path)) {
      TI_WARN("Offline-cache metadata lock {} is busy; skipping metadata dump "
              "to {}.",
              lock_path, path);
      return;
    }
    auto _ = offline_cache::make_metadata_unlocker(lock_path);

    // Merge with old metadata
    if (merge_with_old) {
      LlvmOfflineCache old_data;
      if (LlvmOfflineCacheFileReader::load_meta_data(old_data, path, false)) {
        merge_with(std::move(old_data));
      }
    }

    // Dump metadata
    std::string target_path = get_llvm_cache_metadata_file_path(path);
    write_launch_table(data_, target_path);
  }
  // For debugging (Not safe: without locking)
  TextSerializer ts;
  ts.serialize_to_json("cache", data_);
  ts.write_to_file(get_llvm_cache_metadata_json_file_path(path));
}

void LlvmOfflineCacheFileWriter::merge_with(LlvmOfflineCache &&data) {
  // Note: merge this->data_ with data, new cover old
  auto &new_kernels = data_.kernels;
  auto &new_fields = data_.fields;
  auto &old_kernels = data.kernels;
  auto &old_fields = data.fields;

  for (auto &[k, v] : new_fields) {
    old_fields[k] = std::move(v);
  }
  for (auto &[k, v] : new_kernels) {
    auto iter = old_kernels.find(k);
    if (iter == old_kernels.end()) {
      data.size += v.size;
      old_kernels[k] = std::move(v);
    } else {
      data.size += v.size - iter->second.size;
      iter->second = std::move(v);
    }
  }

  data_ = std::move(data);
}

void LlvmOfflineCacheFileWriter::mangle_offloaded_task_name(
    const std::string &kernel_key,
    LLVMCompiledKernel &compiled_data) {
  if (!mangled_) {
    for (auto &offload : compiled_data.tasks) {
      std::string mangled_name =
          offline_cache::mangle_name(offload.name, kernel_key);
      auto func = compiled_data.module->getFunction(offload.name);
      TI_ASSERT(func != nullptr);
      func->setName(mangled_name);
      offload.name = mangled_name;
    }
  }
}

LlvmOfflineCache::KernelCacheData LlvmOfflineCache::KernelCacheData::clone()
    const {
  auto result = clone_metadata();
  if (compiled_data.module)
    result.compiled_data.module = llvm::CloneModule(*compiled_data.module);
  return result;
}

LlvmOfflineCache::KernelCacheData
LlvmOfflineCache::KernelCacheData::clone_metadata() const {
  LlvmOfflineCache::KernelCacheData result;
  static_cast<LLVM::KernelCallContract &>(result) = *this;
  result.kernel_key = kernel_key;
  result.compiled_data = LLVMCompiledKernel{compiled_data.tasks, nullptr,
                                            compiled_data.module_context_owner,
                                            compiled_data.cuda_max_registers};
  result.size = size;
  result.created_at = created_at;
  result.last_used_at = last_used_at;
  return result;
}

LLVM::CompiledKernelData::InternalData
LlvmOfflineCache::KernelCacheData::convert_to_llvm_ckd_data() const {
  LLVM::CompiledKernelData::InternalData result;
  static_cast<LLVM::KernelCallContract &>(result) = *this;
  result.compiled_data = compiled_data.clone();
  return result;
}

LLVM::CompiledKernelData::InternalData
LlvmOfflineCache::KernelCacheData::take_llvm_ckd_data() && {
  LLVM::CompiledKernelData::InternalData result;
  static_cast<LLVM::KernelCallContract &>(result) = std::move(*this);
  result.compiled_data = std::move(compiled_data);
  return result;
}

}  // namespace taichi::lang
