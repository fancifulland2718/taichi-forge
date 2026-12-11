#include "taichi/runtime/llvm/llvm_offline_cache.h"

#include <queue>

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

}  // namespace

// static
std::unique_ptr<LlvmOfflineCacheFileReader> LlvmOfflineCacheFileReader::make(
    const std::string &path,
    LlvmOfflineCache::Format format) {
  LlvmOfflineCache data;
  if (!load_meta_data(data, path)) {
    return nullptr;
  }
  return std::unique_ptr<LlvmOfflineCacheFileReader>(
      new LlvmOfflineCacheFileReader(io::VirtualDir::from_fs_dir(path),
                                     std::move(data), format));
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
  LlvmOfflineCache data;
  LlvmOfflineCache::Version version{};
  if (!directory || !directory->load_file("metadata.tcb", bytes))
    return nullptr;
  TI_ERROR_IF(!metadata_sha256.empty() &&
                  LLVM::aot_artifact_sha256(llvm::StringRef(
                      reinterpret_cast<const char *>(bytes.data()), bytes.size())) != metadata_sha256,
              "LLVM AOT launch ABI checksum mismatch");
  if (bytes.size() < sizeof(size_t) + sizeof(version) ||
      !read_from_binary(version, bytes.data(), bytes.size(), false) ||
      version[0] != TI_VERSION_MAJOR || version[1] != TI_VERSION_MINOR ||
      version[2] != TI_VERSION_PATCH ||
      !read_from_binary(data, bytes.data(), bytes.size())) {
    return nullptr;
  }
  return std::unique_ptr<LlvmOfflineCacheFileReader>(
      new LlvmOfflineCacheFileReader(std::move(directory), std::move(data),
                                     format));
}

bool LlvmOfflineCacheFileReader::load_meta_data(
    LlvmOfflineCache &data,
    const std::string &cache_file_path,
    bool with_lock) {
  using offline_cache::load_metadata_with_checking;
  using Error = offline_cache::LoadMetadataError;
  const auto tcb_path = get_llvm_cache_metadata_file_path(cache_file_path);

  if (!taichi::path_exists(tcb_path)) {
    TI_DEBUG("File {} not found", tcb_path);
    return false;
  }

  if (!with_lock) {
    return Error::kNoError == load_metadata_with_checking(data, tcb_path);
  }

  std::string lock_path =
      taichi::join_path(cache_file_path, kMetadataFileLockName);
  if (offline_cache::lock_metadata_file(lock_path)) {
    auto _ = offline_cache::make_metadata_unlocker(lock_path);
    return Error::kNoError == load_metadata_with_checking(data, tcb_path);
  }
  TI_WARN("Offline-cache metadata lock {} is busy; skipping metadata load "
          "from {}.",
          lock_path, cache_file_path);
  return false;
}

LlvmOfflineCacheFileReader::LlvmOfflineCacheFileReader(
    std::shared_ptr<const io::VirtualDir> directory,
    LlvmOfflineCache &&data,
    LlvmOfflineCache::Format format)
    : directory_(std::move(directory)),
      data_(std::move(data)),
      format_(format) {
}

size_t LlvmOfflineCacheFileReader::get_num_snode_trees() {
  return data_.fields.size();
}

std::vector<int> LlvmOfflineCacheFileReader::get_snode_tree_ids() const {
  std::vector<int> ids;
  ids.reserve(data_.fields.size());
  for (const auto &[id, field] : data_.fields) {
    ids.push_back(id);
  }
  std::sort(ids.begin(), ids.end());
  return ids;
}

bool LlvmOfflineCacheFileReader::get_field_cache(LLVM::SNodeTreeLayout &res,
                                                 int snode_tree_id) {
  auto itr = data_.fields.find(snode_tree_id);
  if (itr == data_.fields.end()) {
    TI_DEBUG("Cannot find field with snode_tree_id={}", snode_tree_id);
    return false;
  }

  const auto &loaded_field_cache = itr->second;
  res = loaded_field_cache;  // copy assign
  return true;
}

std::unordered_set<int> LlvmOfflineCacheFileReader::get_element_list_tree_ids(
    bool exact) const {
  return LLVM::aot_element_list_tree_ids(data_, exact);
}

bool LlvmOfflineCacheFileReader::has_kernel(const std::string &key) const {
  return data_.kernels.find(key) != data_.kernels.end();
}

const LlvmOfflineCache::KernelCacheData *
LlvmOfflineCacheFileReader::kernel_metadata(const std::string &key) const {
  const auto found = data_.kernels.find(key);
  return found == data_.kernels.end() ? nullptr : &found->second;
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
  auto it = data_.kernels.find(key);
  if (it == data_.kernels.end() || failed_kernels_.count(key)) return false;
  auto &cache = it->second;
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
    data_.kernels.erase(it);
  return true;
}

std::map<std::string, std::vector<int>>
LlvmOfflineCacheFileReader::get_kernel_tree_dependencies() const {
  std::map<std::string, std::vector<int>> result;
  for (const auto &[name, kernel] : data_.kernels)
    result.emplace(name, kernel.used_snode_tree_ids);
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
    if (data_.fields.find(tree_id) == data_.fields.end()) {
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
  auto it = data_.kernels.find(key);
  if (it == data_.kernels.end() || failed_kernels_.count(key))
    return false;
  if (!validate_task_metadata(key, it->second))
    return false;
  res = it->second.clone_metadata();
  return true;
}

bool LlvmOfflineCacheFileReader::get_kernel_cache(
    LlvmOfflineCache::KernelCacheData &res,
    const std::string &key,
    llvm::LLVMContext &llvm_ctx) {
  TI_AUTO_PROF;
  auto itr = data_.kernels.find(key);
  if (itr == data_.kernels.end()) {
    TI_DEBUG("Cannot find kernel={}", key);
    return false;
  }

  auto &kernel_data = itr->second;
  auto &data = kernel_data.compiled_data;
  if (!data.module) {
    data.module = load_module(key, llvm_ctx);
    if (!data.module) {
      data_.kernels.erase(itr);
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
    write_to_binary_file(data_, target_path);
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
