#include "taichi/compilation_manager/kernel_compilation_manager.h"
#include "taichi/system/profiler.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <string_view>

#include "external/PicoSHA2/picosha2.h"
#include "taichi/analysis/offline_cache_util.h"
#include "taichi/codegen/compiled_kernel_data.h"
#include "taichi/common/miniz.h"
#include "taichi/compilation_manager/inproc_disk_mirror.h"
#include "taichi/util/offline_cache.h"
#include "taichi/compilation_manager/private_cache.h"

namespace taichi::lang {

namespace {

std::size_t persist_kernel(const std::string &filename,
                          const std::string &kernel_key,
                          const CompiledKernelData &compiled);

// A valid .tic for a different specialization must also be a miss. Check
// the complete file (including its length fields) before decoding any LLVM.
std::string deployment_digest(const std::string &key, std::string_view bytes) {
  picosha2::hash256_one_by_one hash;
  hash.process(key.begin(), key.end());
  hash.process(bytes.begin(), bytes.end());
  hash.finish();
  return picosha2::get_hash_hex_string(hash);
}

// The full ABI and graph metadata can dwarf the numerical code. Compress
// one verified deployment record at a time, keeping plain TIC for incompressible
// or oversized entries. The outer digest covers the header and payload.
constexpr uint32_t kMaxPackedEntry = 64u << 20;
constexpr size_t kPackedHeader = 1 + sizeof(uint32_t);

void pack_deployment_entry(std::string &bytes) {
  if (bytes.size() <= kPackedHeader || bytes.size() > kMaxPackedEntry)
    return;
  const auto size = static_cast<uint32_t>(bytes.size());
  std::string packed(size, '\0');
  packed[0] = 'Z';
  std::memcpy(packed.data() + 1, &size, sizeof(size));
  mz_ulong capacity = size - kPackedHeader;
  if (mz_compress2(reinterpret_cast<unsigned char *>(packed.data() + kPackedHeader),
                   &capacity, reinterpret_cast<const unsigned char *>(bytes.data()),
                   size, 1) == MZ_OK && capacity + kPackedHeader < size) {
    packed.resize(capacity + kPackedHeader);
    bytes.swap(packed);
  }
}

bool unpack_deployment_entry(std::string &bytes) {
  if (bytes.empty() || bytes.front() != 'Z')
    return !bytes.empty();
  if (bytes.size() <= kPackedHeader)
    return false;
  uint32_t size;
  std::memcpy(&size, bytes.data() + 1, sizeof(size));
  if (size <= bytes.size() || size > kMaxPackedEntry)
    return false;
  std::string raw(size, '\0');
  mz_ulong written = size, consumed = bytes.size() - kPackedHeader;
  const auto *src = reinterpret_cast<const unsigned char *>(bytes.data());
  if (mz_uncompress2(reinterpret_cast<unsigned char *>(raw.data()), &written,
                     src + kPackedHeader, &consumed) != MZ_OK ||
      written != size || consumed != bytes.size() - kPackedHeader)
    return false;
  bytes.swap(raw);
  return true;
}

std::string cache_prefix_from_metadata_filename(
    const std::string &metadata_filename) {
  constexpr std::string_view kMetadataExtension = ".tcb";
  if (metadata_filename.size() > kMetadataExtension.size() &&
      metadata_filename.compare(metadata_filename.size() -
                                    kMetadataExtension.size(),
                                kMetadataExtension.size(),
                                kMetadataExtension.data(),
                                kMetadataExtension.size()) == 0) {
    return metadata_filename.substr(0,
                                    metadata_filename.size() -
                                        kMetadataExtension.size());
  }
  return metadata_filename;
}

void record_if_enabled(const std::atomic<bool> &enabled,
                       std::atomic<std::uint64_t> &counter,
                       std::uint64_t value = 1) noexcept {
  if (enabled.load(std::memory_order_relaxed)) {
    counter.fetch_add(value, std::memory_order_relaxed);
  }
}

bool relocatable_reuse_enabled_from_environment() {
  const char *value = std::getenv("TI_ENABLE_SNODE_EXECUTABLE_REUSE");
  if (value == nullptr) {
    return true;
  }
  std::string normalized(value);
  std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                 [](unsigned char ch) {
                   return static_cast<char>(std::tolower(ch));
                 });
  return normalized != "0" && normalized != "false" &&
         normalized != "off" && normalized != "no";
}

}  // namespace

namespace offline_cache {

template <>
struct CacheCleanerUtils<CacheData> {
  using MetadataType = CacheData;
  using KernelMetaData = typename MetadataType::KernelMetadata;

  // To save metadata as file
  static bool save_metadata(const CacheCleanerConfig &config,
                            const MetadataType &data) {
    write_to_binary_file(
        data, taichi::join_path(config.path, config.metadata_filename));
    return true;
  }

  static bool save_debugging_metadata(const CacheCleanerConfig &config,
                                      const MetadataType &data) {
    return true;
  }

  // To get cache files name
  static std::vector<std::string> get_cache_files(
      const CacheCleanerConfig &config,
      const KernelMetaData &kernel_meta) {
    auto fn = fmt::format(KernelCompilationManager::kCacheFilenameFormat,
                          cache_prefix_from_metadata_filename(
                              config.metadata_filename),
                          kernel_meta.kernel_key);
    return {fn};
  }

  // To remove other files except cache files and offline cache metadta files
  static void remove_other_files(const CacheCleanerConfig &config) {
    // Do nothing
  }

  // To check if a file is cache file
  static bool is_valid_cache_file(const CacheCleanerConfig &config,
                                  const std::string &name) {
    std::string ext = filename_extension(name);
    const auto prefix =
        cache_prefix_from_metadata_filename(config.metadata_filename) + "_";
    return ext == kTiCacheFilenameExt && name.rfind(prefix, 0) == 0;
  }
};

}  // namespace offline_cache

KernelCompilationManager::KernelCompilationManager(Config config)
    : config_(std::move(config)),
      relocatable_reuse_enabled_(
          relocatable_reuse_enabled_from_environment()) {
  TI_DEBUG("Create KernelCompilationManager with offline_cache_file_path = {}",
           config_.offline_cache_path);
}

std::string KernelCompilationManager::cache_file_prefix(Arch arch) {
  return fmt::format("ticache_{}_s{}", arch_name(arch),
                     offline_cache_schema_version(arch));
}

std::string KernelCompilationManager::metadata_filename(Arch arch) {
  return fmt::format(kMetadataFilenameFormat, arch_name(arch),
                     offline_cache_schema_version(arch));
}

std::string KernelCompilationManager::metadata_lock_name(Arch arch) {
  return fmt::format(kMetadataLockNameFormat, arch_name(arch),
                     offline_cache_schema_version(arch));
}

void KernelCompilationManager::ensure_metadata_loaded_locked(Arch arch) {
  const auto next_metadata_filename = metadata_filename(arch);
  if (metadata_loaded_) {
    TI_ASSERT_INFO(
        metadata_filename_ == next_metadata_filename,
        "KernelCompilationManager cannot switch offline-cache metadata shard "
        "from {} to {} within one Program",
        metadata_filename_, next_metadata_filename);
    return;
  }

  metadata_filename_ = next_metadata_filename;
  metadata_lock_name_ = metadata_lock_name(arch);
  cache_file_prefix_ = cache_file_prefix(arch);
  metadata_loaded_ = true;

  auto filepath = join_path(config_.offline_cache_path, metadata_filename_);
  auto lock_path = join_path(config_.offline_cache_path, metadata_lock_name_);
  if (path_exists(filepath) && private_cache::admissible(filepath)) {
    if (offline_cache::lock_metadata_file(lock_path)) {
      auto _ = offline_cache::make_metadata_unlocker(lock_path);
      offline_cache::load_metadata_with_checking(cached_data_, filepath);
    } else {
      TI_WARN(
          "Offline-cache metadata lock {} is busy; skipping metadata load "
          "from {}.",
          lock_path, config_.offline_cache_path);
    }
  }
}

const CompiledKernelData &KernelCompilationManager::load_or_compile(
    const KernelCompileRequest &request,
    const Kernel &kernel_def) {
  return load_or_compile_execution_handle(request, kernel_def)->compiled();
}

std::shared_ptr<KernelExecutionHandle>
KernelCompilationManager::load_or_compile_execution_handle(
    const KernelCompileRequest &request,
    const Kernel &kernel_def,
    const std::function<std::unique_ptr<Kernel>()> &restore_source) {
  const auto &compile_config = request.config();
  const auto &caps = request.device_caps();
  auto cache_mode = get_cache_mode(compile_config.offline_cache, kernel_def);
  const auto kernel_key = make_kernel_key(compile_config, caps, kernel_def);

  // P5.a — serialize all cache-map mutation with cache_mutex_. Heavy
  // compile work happens OUTSIDE the lock inside
  // compile_and_cache_kernel().
  std::unique_lock<std::mutex> lock(cache_mutex_);
  if (cache_mode == CacheData::MemAndDiskCache) {
    ensure_metadata_loaded_locked(compile_config.arch);
  }

  // Wait-loop: another worker may already be compiling this exact key. If
  // so, we block on cache_cv_ and re-probe the cache on wake-up.
  while (true) {
    if (auto *cached = try_load_cached_kernel_locked(
            kernel_def, kernel_key, compile_config.arch, cache_mode)) {
      return ensure_execution_handle_locked(*cached);
    }
    if (in_progress_keys_.count(kernel_key) == 0) {
      break;  // We are responsible for compiling this key.
    }
    cache_cv_.wait(lock);
  }

  // P-Compile-2-B4: attempt a disk load outside the lock before compiling —
  // multiple workers can therefore do their respective disk reads in
  // parallel rather than serializing through `cache_mutex_`.
  // A completed artifact can outlive a killed process before its metadata
  // index was flushed. Probe the exact backend/schema/key filename even if
  // the index is absent; load_ckd still validates the serialized artifact.
  const bool disk_candidate = cache_mode == CacheData::MemAndDiskCache;

  in_progress_keys_.insert(kernel_key);
  // Drop the lock across compile() — the compile step is pure work on
  // kernel_def / compile_config (both const here) plus per-thread LLVM
  // context, so it is safe to run concurrently with other workers.
  lock.unlock();

  std::unique_ptr<CompiledKernelData> compiled;
  std::string logical_kernel_key;
  bool from_disk = false;
  std::size_t persisted_size = 0;
  try {
    if (disk_candidate) {
      compiled = load_ckd(kernel_key, compile_config.arch, &persisted_size);
      if (compiled) {
        from_disk = true;
        record_if_enabled(executable_lifecycle_telemetry_.enabled,
                          executable_lifecycle_telemetry_.disk_loads);
        TI_DEBUG("Create kernel '{}' from disk cache (key='{}', unlocked)",
                 kernel_def.get_name(), kernel_key);
      }
    }
    if (!compiled) {
      record_if_enabled(executable_lifecycle_telemetry_.enabled,
                        executable_lifecycle_telemetry_.compiler_invocations);
      if (restore_source) {
        // Only the worker that owns the miss imports the numerical closure.
        auto source = restore_source();
        TI_ASSERT(source && make_kernel_key(compile_config, caps, *source) == kernel_key);
        compiled = compile_kernel(request, *source);
      } else {
        compiled = compile_kernel(request, kernel_def);
      }
    }
    // Logical identity is needed only when this thread installs a cache miss.
    // Keep its serialization and SHA-256 work off the memory-cache hit path,
    // and outside cache_mutex_ so unrelated cache traffic remains concurrent.
    logical_kernel_key =
        make_kernel_semantic_key(compile_config, caps, kernel_def);
    if (disk_candidate) {
      // A new standalone entry gets its final code at
      // registration. Publish the complete record once at owner teardown.
      if (persisted_size == 0 && kernel_key.front() != 'U') {
        // Serialize only the new artifact, outside cache_mutex_. Do not
        // rewrite the growing metadata index after every kernel (O(N^2)).
        persisted_size =
            persist_kernel(make_filename(kernel_key), kernel_key, *compiled);
      }
    }
  } catch (...) {
    lock.lock();
    in_progress_keys_.erase(kernel_key);
    cache_cv_.notify_all();
    throw;
  }

  lock.lock();
  if (from_disk) {
    // Refresh the metadata entry's `last_used_at` so cache pruning sees a
    // recent access. The previous (locked) `try_load_cached_kernel_locked`
    // path used to do this; preserve that behavior under the unlocked
    // disk-load path.
    auto it = cached_data_.kernels.find(kernel_key);
    if (it != cached_data_.kernels.end()) {
      it->second.last_used_at = std::time(nullptr);
      updated_data_.push_back(&it->second);
    }
  }
  auto &result = install_compiled_kernel_locked(
      kernel_key, logical_kernel_key, kernel_def.optimization_spec_identity(),
      cache_mode, std::move(compiled));
  result.size = persisted_size;
  in_progress_keys_.erase(kernel_key);
  cache_cv_.notify_all();
  return ensure_execution_handle_locked(result);
}

const CompiledKernelData *KernelCompilationManager::find_cached_kernel(
    const std::string &kernel_key,
    const Kernel &kernel_def,
    Arch arch,
    bool offline_cache) {
  if (kernel_key.empty()) {
    return nullptr;
  }
  const auto cache_mode = get_cache_mode(offline_cache, kernel_def);
  std::lock_guard<std::mutex> lock(cache_mutex_);
  if (cache_mode == CacheData::MemAndDiskCache) {
    ensure_metadata_loaded_locked(arch);
  }
  const auto *entry =
      try_load_cached_kernel_locked(kernel_def, kernel_key, arch, cache_mode);
  return entry ? entry->compiled_kernel_data.get() : nullptr;
}

std::shared_ptr<KernelExecutionHandle>
KernelCompilationManager::find_cached_execution_handle(
    const std::string &kernel_key,
    const Kernel &kernel_def,
    Arch arch,
    bool offline_cache) {
  if (kernel_key.empty()) {
    return nullptr;
  }
  const auto cache_mode = get_cache_mode(offline_cache, kernel_def);
  std::lock_guard<std::mutex> lock(cache_mutex_);
  if (cache_mode == CacheData::MemAndDiskCache) {
    ensure_metadata_loaded_locked(arch);
  }
  if (auto found = caching_kernels_.find(kernel_key);
      found != caching_kernels_.end() && found->second.compiled_kernel_data) {
    record_if_enabled(executable_lifecycle_telemetry_.enabled,
                      executable_lifecycle_telemetry_.memory_cache_hits);
    return ensure_execution_handle_locked(found->second);
  }
  if (cache_mode == CacheData::MemAndDiskCache) {
    if (auto found = cached_data_.kernels.find(kernel_key);
        found != cached_data_.kernels.end() &&
        found->second.compiled_kernel_data != nullptr) {
      record_if_enabled(executable_lifecycle_telemetry_.enabled,
                        executable_lifecycle_telemetry_.loaded_cache_hits);
      return ensure_execution_handle_locked(found->second);
    }
  }
  return nullptr;
}

void KernelCompilationManager::dump() {
  // P5.a — take a consistent snapshot of the in-memory caches before
  // touching disk. `dump()` is typically called at Program shutdown from
  // the main thread, but lock defensively so it stays correct if a worker
  // is still finishing a compile during shutdown.
  std::lock_guard<std::mutex> guard(cache_mutex_);

  if (caching_kernels_.empty() && updated_data_.empty()) {
    return;
  }
  bool has_disk_cache_work = !updated_data_.empty();
  if (!has_disk_cache_work) {
    for (const auto &[_, kernel] : caching_kernels_) {
      if (kernel.cache_mode == CacheData::MemAndDiskCache) {
        has_disk_cache_work = true;
        break;
      }
    }
  }
  if (!has_disk_cache_work) {
    caching_kernels_.clear();
    return;
  }
  if (metadata_filename_.empty()) {
    caching_kernels_.clear();
    updated_data_.clear();
    return;
  }

  auto filepath = join_path(config_.offline_cache_path, metadata_filename_);
  auto lock_path = join_path(config_.offline_cache_path, metadata_lock_name_);

  if (!private_cache::admissible(filepath, true)) {
    caching_kernels_.clear();
    updated_data_.clear();
    return;
  }
  // Keep serialization outside the cross-process metadata lock. Unused
  // entries can still supply verified bitcode if no object was requested.
  for (auto &[key, kernel] : caching_kernels_) {
    if (key.front() == 'U' && kernel.cache_mode == CacheData::MemAndDiskCache &&
        kernel.size == 0) {
      kernel.size = persist_kernel(make_filename(key), key,
                                   *kernel.compiled_kernel_data);
    }
  }
  if (!offline_cache::lock_metadata_file(lock_path)) {
    TI_WARN("Offline-cache metadata lock {} is busy; skipping metadata dump "
            "to {}.",
            lock_path, config_.offline_cache_path);
    caching_kernels_.clear();  // Ignore the caching kernels
    updated_data_.clear();
    return;
  }

  auto _ = offline_cache::make_metadata_unlocker(lock_path);
  CacheData data;
  data.version[0] = TI_VERSION_MAJOR;
  data.version[1] = TI_VERSION_MINOR;
  data.version[2] = TI_VERSION_PATCH;
  auto &kernels = data.kernels;
  // Load old cached data
  offline_cache::load_metadata_with_checking(data, filepath);
  // Update the cached data
  for (const auto *e : updated_data_) {
    auto iter = kernels.find(e->kernel_key);
    if (e->cache_mode == CacheData::MemCache) {
      // Deserialized index records only refresh existing timestamps, as in
      // ordinary JIT. A private build's newly released records retain their
      // MemAndDiskCache mode and must also publish missing index entries.
      if (iter != kernels.end())
        iter->second.last_used_at = e->last_used_at;
      continue;
    }
    if (iter != kernels.end())
      data.size -= std::min(data.size, iter->second.size);
    data.size += e->size;
    kernels[e->kernel_key] = *e;
  }
  // Add new data (a reloaded key supersedes its earlier released metadata).
  for (auto &[kernel_key, kernel] : caching_kernels_) {
    if (kernel.cache_mode == CacheData::MemAndDiskCache) {
      if (kernel.size == 0) {
        kernel.size = persist_kernel(make_filename(kernel_key), kernel_key,
                                     *kernel.compiled_kernel_data);
      }
      if (kernel.size != 0) {
        auto old = kernels.find(kernel_key);
        if (old != kernels.end()) {
          data.size -= std::min(data.size, old->second.size);
        }
        data.size += kernel.size;
        kernels[kernel_key] = std::move(kernel);
      }
    }
  }
  // Clear caching_kernels_
  caching_kernels_.clear();
  // Artifacts were already atomically published; only update the index here.
  // Dump offline cache metadata
  if (!kernels.empty()) {
    write_to_binary_file(data, filepath);
  }
  updated_data_.clear();
}

void KernelCompilationManager::release_build_cache() {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  TI_ASSERT(in_progress_keys_.empty());
  for (auto &[key, kernel] : caching_kernels_) {
    if (kernel.cache_mode == CacheData::MemAndDiskCache && kernel.size != 0) {
      kernel.execution_handle.reset();
      kernel.compiled_kernel_data.reset();
      // Move only inert metadata to the existing index. References/pointers to
      // unordered_map elements survive rehash and insert_or_assign; pending
      // updated_data_ entries therefore remain valid, including a reloaded key.
      auto previous = cached_data_.kernels.find(key);
      if (previous != cached_data_.kernels.end())
        cached_data_.size -= std::min(cached_data_.size, previous->second.size);
      cached_data_.size += kernel.size;
      auto item = cached_data_.kernels.insert_or_assign(key, std::move(kernel));
      updated_data_.push_back(&item.first->second);
    }
  }
  caching_kernels_.clear();
  // cached_data_ is the disk metadata index; loads install their parsed IR in
  // caching_kernels_, never in that index. Do not rescan the entire index.
  execution_handles_.prune();
}

void KernelCompilationManager::clear() {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  std::uint64_t retired = caching_kernels_.size();
  for (auto &[_, kernel] : caching_kernels_) {
    if (kernel.execution_handle != nullptr) {
      kernel.execution_handle->retire();
    }
  }
  for (const auto &[_, kernel] : cached_data_.kernels) {
    retired += kernel.compiled_kernel_data != nullptr ? 1 : 0;
  }
  for (auto &[_, kernel] : cached_data_.kernels) {
    if (kernel.execution_handle != nullptr) {
      kernel.execution_handle->retire();
    }
  }
  record_if_enabled(executable_lifecycle_telemetry_.enabled,
                    executable_lifecycle_telemetry_.templates_retired,
                    retired);
  caching_kernels_.clear();
  cached_data_.kernels.clear();
  cached_data_.size = 0;
  updated_data_.clear();
  in_progress_keys_.clear();
  relocatable_templates_.clear();
  relocatable_candidate_keys_.clear();
  execution_handles_.prune();
}

void KernelCompilationManager::invalidate_snode_tree(
    int tree_id,
    const std::vector<SNodeTreeDependency> &active_dependencies) {
  auto dependency_snapshot = [&](const KernelCacheData &kernel) {
    std::vector<SNodeTreeDependency> result;
    if (kernel.compiled_kernel_data == nullptr) {
      return result;
    }
    for (int dependency_id : kernel.compiled_kernel_data->snode_tree_ids()) {
      const auto found = std::find_if(
          active_dependencies.begin(), active_dependencies.end(),
          [dependency_id](const auto &dependency) {
            return dependency.tree_id == dependency_id;
          });
      if (found == active_dependencies.end()) {
        return std::vector<SNodeTreeDependency>{};
      }
      result.push_back(*found);
    }
    return result;
  };
  auto retain_relocatable_template = [&](const std::string &kernel_key,
                                         KernelCacheData &kernel) {
    if (!relocatable_reuse_enabled_ ||
        relocatable_candidate_keys_.find(kernel_key) ==
            relocatable_candidate_keys_.end() ||
        kernel.compiled_kernel_data == nullptr ||
        !kernel.compiled_kernel_data->snode_relocation_descriptor()
             .reuse_admitted) {
      return;
    }
    auto dependencies = dependency_snapshot(kernel);
    if (dependencies.size() !=
        kernel.compiled_kernel_data->snode_tree_ids().size()) {
      return;
    }
    auto &entry = relocatable_templates_[kernel_key];
    entry.compiled = kernel.compiled_kernel_data;
    entry.dependencies = std::move(dependencies);
    entry.last_used = ++relocatable_template_clock_;
  };
  auto depends_on_tree = [tree_id](const KernelCacheData &kernel) {
    if (!kernel.compiled_kernel_data) {
      return false;
    }
    const auto &tree_ids = kernel.compiled_kernel_data->snode_tree_ids();
    return std::find(tree_ids.begin(), tree_ids.end(), tree_id) !=
           tree_ids.end();
  };

  std::unique_lock<std::mutex> lock(cache_mutex_);
  cache_cv_.wait(lock, [this] { return in_progress_keys_.empty(); });

  for (auto iter = caching_kernels_.begin();
       iter != caching_kernels_.end();) {
    if (depends_on_tree(iter->second)) {
      retain_relocatable_template(iter->first, iter->second);
      if (iter->second.execution_handle != nullptr) {
        iter->second.execution_handle->retire();
      }
      record_if_enabled(executable_lifecycle_telemetry_.enabled,
                        executable_lifecycle_telemetry_.templates_retired);
      iter = caching_kernels_.erase(iter);
    } else {
      ++iter;
    }
  }

  for (auto iter = cached_data_.kernels.begin();
       iter != cached_data_.kernels.end();) {
    if (!depends_on_tree(iter->second)) {
      ++iter;
      continue;
    }
    KernelCacheData *entry = &iter->second;
    retain_relocatable_template(iter->first, *entry);
    if (entry->execution_handle != nullptr) {
      entry->execution_handle->retire();
    }
    record_if_enabled(executable_lifecycle_telemetry_.enabled,
                      executable_lifecycle_telemetry_.templates_retired);
    updated_data_.erase(
        std::remove(updated_data_.begin(), updated_data_.end(), entry),
        updated_data_.end());
    cached_data_.size =
        iter->second.size > cached_data_.size
            ? 0
            : cached_data_.size - iter->second.size;
    iter = cached_data_.kernels.erase(iter);
  }
  execution_handles_.prune();
}

bool KernelCompilationManager::register_relocatable_template_candidate(
    const std::string &kernel_key) {
  if (!relocatable_reuse_enabled_ || kernel_key.empty()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(cache_mutex_);
  // Frontend materialization precedes backend compilation. Registration only
  // records that this exact key has a structurally complete direct-Field
  // consumer; archiving later still requires the compiler-emitted descriptor
  // to admit reuse.
  relocatable_candidate_keys_.insert(kernel_key);
  return true;
}

bool KernelCompilationManager::has_relocatable_template(
    const std::string &kernel_key) const {
  if (!relocatable_reuse_enabled_ || kernel_key.empty()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(cache_mutex_);
  return relocatable_templates_.find(kernel_key) !=
         relocatable_templates_.end();
}

std::shared_ptr<KernelExecutionHandle>
KernelCompilationManager::instantiate_relocatable_execution_handle(
    const std::string &kernel_key,
    const std::vector<SNodeTreeDependency> &current_dependencies) {
  if (!relocatable_reuse_enabled_) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(cache_mutex_);
  auto found = relocatable_templates_.find(kernel_key);
  if (found == relocatable_templates_.end()) {
    return nullptr;
  }
  auto &source = found->second;
  if (source.dependencies.size() != current_dependencies.size()) {
    return nullptr;
  }
  for (std::size_t i = 0; i < source.dependencies.size(); ++i) {
    if (source.dependencies[i].tree_id != current_dependencies[i].tree_id ||
        source.dependencies[i].layout_fingerprint !=
            current_dependencies[i].layout_fingerprint) {
      return nullptr;
    }
  }
  source.last_used = ++relocatable_template_clock_;
  auto [active, inserted] = caching_kernels_.try_emplace(kernel_key);
  auto &binding = active->second;
  if (inserted) {
    binding.kernel_key = kernel_key;
    binding.created_at = binding.last_used_at = std::time(nullptr);
    binding.cache_mode = CacheData::MemCache;
    binding.compiled_kernel_data = source.compiled;
  } else {
    TI_ASSERT(binding.compiled_kernel_data == source.compiled);
  }
  auto handle = ensure_execution_handle_locked(binding);
  if (inserted) {
    record_if_enabled(executable_lifecycle_telemetry_.enabled,
                      executable_lifecycle_telemetry_.relocatable_template_hits);
    record_if_enabled(
        executable_lifecycle_telemetry_.enabled,
        executable_lifecycle_telemetry_.relocatable_bindings_created);
  }
  return handle;
}

std::uint64_t KernelCompilationManager::reclaim_relocatable_templates(
    std::size_t maximum_resident) {
  std::lock_guard<std::mutex> lock(cache_mutex_);
  std::uint64_t reclaimed = 0;
  while (relocatable_templates_.size() > maximum_resident) {
    auto victim = relocatable_templates_.end();
    for (auto iter = relocatable_templates_.begin();
         iter != relocatable_templates_.end(); ++iter) {
      // An archive-only payload has exactly one strong owner. A Graph/AOT
      // lease or active generation binding makes the template pinned; never
      // erase the accounting owner while such a lease is live.
      if (iter->second.compiled.use_count() != 1) {
        continue;
      }
      if (victim == relocatable_templates_.end() ||
          iter->second.last_used < victim->second.last_used) {
        victim = iter;
      }
    }
    if (victim == relocatable_templates_.end()) {
      break;
    }
    relocatable_candidate_keys_.erase(victim->first);
    relocatable_templates_.erase(victim);
    ++reclaimed;
  }
  record_if_enabled(
      executable_lifecycle_telemetry_.enabled,
      executable_lifecycle_telemetry_.relocatable_template_reclaims,
      reclaimed);
  return reclaimed;
}

void KernelCompilationManager::set_executable_lifecycle_telemetry_enabled(
    bool enabled) noexcept {
  executable_lifecycle_telemetry_.enabled.store(enabled,
                                                std::memory_order_relaxed);
}

KernelExecutableLifecycleStatistics
KernelCompilationManager::executable_lifecycle_statistics(bool reset) {
  KernelExecutableLifecycleStatistics result;
  result.enabled = executable_lifecycle_telemetry_.enabled.load(
      std::memory_order_relaxed);
  const auto read = [reset](std::atomic<std::uint64_t> &counter) {
    return reset ? counter.exchange(0, std::memory_order_relaxed)
                 : counter.load(std::memory_order_relaxed);
  };
  result.memory_cache_hits =
      read(executable_lifecycle_telemetry_.memory_cache_hits);
  result.loaded_cache_hits =
      read(executable_lifecycle_telemetry_.loaded_cache_hits);
  result.disk_loads = read(executable_lifecycle_telemetry_.disk_loads);
  result.compiler_invocations =
      read(executable_lifecycle_telemetry_.compiler_invocations);
  result.templates_installed =
      read(executable_lifecycle_telemetry_.templates_installed);
  result.templates_retired =
      read(executable_lifecycle_telemetry_.templates_retired);
  result.relocatable_template_hits =
      read(executable_lifecycle_telemetry_.relocatable_template_hits);
  result.relocatable_bindings_created =
      read(executable_lifecycle_telemetry_.relocatable_bindings_created);
  result.relocatable_template_reclaims =
      read(executable_lifecycle_telemetry_.relocatable_template_reclaims);
  {
    std::lock_guard<std::mutex> guard(cache_mutex_);
    for (const auto &[_, kernel] : caching_kernels_) {
      result.resident_templates +=
          kernel.compiled_kernel_data != nullptr ? 1 : 0;
    }
    for (const auto &[_, kernel] : cached_data_.kernels) {
      result.resident_templates +=
          kernel.compiled_kernel_data != nullptr ? 1 : 0;
    }
    result.in_progress_compiles = in_progress_keys_.size();
    result.relocatable_templates = relocatable_templates_.size();
    execution_handles_.for_each_live([&](const auto &handle) {
      if (handle->active()) {
        ++result.live_handles;
      } else {
        ++result.retired_handles;
        if (!handle->compiled().snode_relocation_descriptor()
                 .reuse_admitted) {
          ++result.retired_generation_bound_handles;
        }
      }
      const auto owner_floor = handle->active() ? 2L : 1L;
      if (handle.use_count() > owner_floor) {
        // The snapshot is always one owner. Active handles normally have a
        // second cache owner; retired handles do not. Any owner above that
        // state-specific floor is an ordinary/Graph/AOT/in-flight lease.
        ++result.pinned_handles;
      }
    });
    result.handle_inline_bytes =
        (result.live_handles + result.retired_handles) *
        sizeof(KernelExecutionHandle);
  }
  return result;
}

void KernelCompilationManager::clean_offline_cache(
    offline_cache::CleanCachePolicy policy,
    int max_bytes,
    double cleaning_factor,
    Arch arch) {
  using CacheCleaner = offline_cache::CacheCleaner<CacheData>;
  offline_cache::CacheCleanerConfig config;
  config.path = config_.offline_cache_path;
  config.policy = policy;
  config.cleaning_factor = cleaning_factor;
  config.max_size = max_bytes;
  {
    std::lock_guard<std::mutex> guard(cache_mutex_);
    const auto clean_metadata_filename = metadata_filename(arch);
    TI_ASSERT_INFO(
        !metadata_loaded_ || metadata_filename_ == clean_metadata_filename,
        "KernelCompilationManager cannot clean offline-cache metadata shard "
        "{} while loaded shard is {}",
        clean_metadata_filename, metadata_filename_);
    config.metadata_filename = clean_metadata_filename;
    config.metadata_lock_name = metadata_lock_name(arch);
  }
  config.debugging_metadata_filename = "";
  const auto metadata = join_path(config.path, config.metadata_filename);
  if (path_exists(metadata) && private_cache::admissible(metadata))
    CacheCleaner::run(config);
}

std::string KernelCompilationManager::make_filename(
    const std::string &kernel_key) const {
  TI_ASSERT(!cache_file_prefix_.empty());
  return join_path(config_.offline_cache_path,
                   fmt::format(kCacheFilenameFormat, cache_file_prefix_,
                               kernel_key));
}

std::unique_ptr<CompiledKernelData> KernelCompilationManager::compile_kernel(
    const KernelCompileRequest &request,
    const Kernel &kernel_def) const {
  TI_COMPILE_PROFILER("cpp.compile.kernel");
  auto &compiler = *config_.kernel_compiler;
  GraphKernelMetadata graph_metadata;
  auto ir = [&]() {
    TI_COMPILE_PROFILER("cpp.compile.ir_pipeline");
    return lower_kernel_ir(request, kernel_def, &graph_metadata);
  }();
  auto ckd = [&]() {
    TI_COMPILE_PROFILER("cpp.compile.backend_codegen");
    return compiler.compile(request, kernel_def, *ir);
  }();
  ckd->set_graph_metadata(std::move(graph_metadata));
  {
    TI_COMPILE_PROFILER("cpp.compile.ckd_check");
    TI_ASSERT(ckd->check() == CompiledKernelData::Err::kNoError);
  }
  return ckd;
}

std::string KernelCompilationManager::make_kernel_key(
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def) const {
  return kernel_def.get_or_create_kernel_key_for_cache(compile_config, caps);
}

std::string KernelCompilationManager::make_kernel_semantic_key(
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def) const {
  if (!kernel_def.has_persistent_cache_source()) {
    const auto context_key = get_hashed_offline_cache_semantic_key_context(
        compile_config, caps, (Kernel *)&kernel_def);
    return "N" + context_key + "_" + kernel_def.get_name();
  }
  return get_hashed_offline_cache_semantic_key(
      compile_config, caps, (Kernel *)&kernel_def);
}

KernelCompilationManager::KernelCacheData *
KernelCompilationManager::try_load_cached_kernel_locked(
    const Kernel &kernel_def,
    const std::string &kernel_key,
    Arch arch,
    CacheData::CacheMode cache_mode) {
  // Precondition: cache_mutex_ held by caller.
  {  // Find in memory-cache (caching_kernels_)
    auto &kernels = caching_kernels_;
    auto iter = kernels.find(kernel_key);
    if (iter != kernels.end() && iter->second.compiled_kernel_data) {
      record_if_enabled(executable_lifecycle_telemetry_.enabled,
                        executable_lifecycle_telemetry_.memory_cache_hits);
      TI_DEBUG("Create kernel '{}' from in-memory cache (key='{}')",
               kernel_def.get_name(), kernel_key);
      return &iter->second;
    }
  }
  // Find in disk-cache (cached_data_)
  if (cache_mode == CacheData::MemAndDiskCache) {
    auto &kernels = cached_data_.kernels;
    auto iter = kernels.find(kernel_key);
    if (iter != kernels.end()) {
      auto &k = iter->second;
      if (k.compiled_kernel_data) {
        record_if_enabled(executable_lifecycle_telemetry_.enabled,
                          executable_lifecycle_telemetry_.loaded_cache_hits);
        TI_DEBUG("Create kernel '{}' from cache (key='{}')",
                 kernel_def.get_name(), kernel_key);
        return &k;
      }
      // P-Compile-2-B4: do NOT call `load_ckd` while holding
      // `cache_mutex_`. Disk I/O is moved out into `load_or_compile`'s
      // unlocked region; we just signal "not in mem yet" by returning
      // nullptr, and the caller will probe disk after dropping the lock.
    }
  }
  return nullptr;
}

std::shared_ptr<KernelExecutionHandle>
KernelCompilationManager::ensure_execution_handle_locked(
    KernelCacheData &kernel) {
  TI_ASSERT(kernel.compiled_kernel_data != nullptr);
  if (kernel.execution_handle == nullptr ||
      !kernel.execution_handle->active()) {
    const auto identity = next_execution_handle_identity_.fetch_add(
        1, std::memory_order_relaxed);
    TI_ERROR_IF(identity == 0 ||
                    identity == std::numeric_limits<std::uint64_t>::max(),
                "Kernel execution handle identity space exhausted; call "
                "ti.reset().");
    kernel.execution_handle = std::make_shared<KernelExecutionHandle>(
        identity, kernel.compiled_kernel_data);
    execution_handles_.add(kernel.execution_handle);
  }
  return kernel.execution_handle;
}

KernelCompilationManager::KernelCacheData &
KernelCompilationManager::install_compiled_kernel_locked(
    const std::string &kernel_key,
    const std::string &logical_kernel_key,
    const std::string &optimization_spec_identity,
    CacheData::CacheMode cache_mode,
    std::unique_ptr<CompiledKernelData> compiled) {
  // Precondition: cache_mutex_ held by caller; `kernel_key` is present in
  // `in_progress_keys_` and is NOT yet in caching_kernels_.
  TI_DEBUG_IF(cache_mode == CacheData::MemAndDiskCache,
              "Cache kernel (key='{}')", kernel_key);
  // Only this thread owns the in-progress key. A private producer can retain
  // disk metadata here after releasing its IR; replace that empty record.
  const auto prior = caching_kernels_.find(kernel_key);
  TI_ASSERT(prior == caching_kernels_.end() ||
            (prior->second.compiled_kernel_data == nullptr &&
             prior->second.execution_handle == nullptr));
  compiled->set_kernel_identity(kernel_key);
  compiled->set_logical_kernel_identity(logical_kernel_key);
  compiled->set_optimization_spec_identity(optimization_spec_identity);
  KernelCacheData k;
  k.kernel_key = kernel_key;
  k.created_at = k.last_used_at = std::time(nullptr);
  k.compiled_kernel_data = std::move(compiled);
  k.size = 0;  // The caller supplies the published size after installation.
  k.cache_mode = cache_mode;
  auto &kernel_data = (caching_kernels_[kernel_key] = std::move(k));
  record_if_enabled(executable_lifecycle_telemetry_.enabled,
                    executable_lifecycle_telemetry_.templates_installed);
  return kernel_data;
}

std::unique_ptr<CompiledKernelData> KernelCompilationManager::load_build_object(
    const std::string &key, Arch arch) {
  if (key.size() != 65 || key.front() != 'T' ||
      key.find_first_not_of("0123456789abcdef", 1) != std::string::npos)
    return nullptr;
  {
    std::lock_guard<std::mutex> guard(cache_mutex_);
    ensure_metadata_loaded_locked(arch);
  }
  auto object = load_ckd(key, arch);
  if (object) {
    record_if_enabled(executable_lifecycle_telemetry_.enabled,
                      executable_lifecycle_telemetry_.disk_loads);
    std::lock_guard<std::mutex> guard(cache_mutex_);
    auto found = cached_data_.kernels.find(key);
    if (found != cached_data_.kernels.end()) {
      found->second.last_used_at = std::time(nullptr);
      updated_data_.push_back(&found->second);
    }
  }
  return object;
}

std::unique_ptr<CompiledKernelData> KernelCompilationManager::load_ckd(
    const std::string &kernel_key,
    Arch arch, std::size_t *size) {
  // P1.b — try the in-process bytes mirror first. On a hit we skip the
  // file open + read entirely; on a miss we fall through to disk and
  // populate the mirror with the bytes we just read so that the *next*
  // Program hits it.
  auto deserialize_from = [&](std::istream &is) -> std::unique_ptr<CompiledKernelData> {
    CompiledKernelData::Err err;
    auto ckd = CompiledKernelData::load(is, &err);
    if (err != CompiledKernelData::Err::kNoError) {
      return nullptr;
    }
    if (auto cerr = ckd->check(); cerr != CompiledKernelData::Err::kNoError) {
      return nullptr;
    }
    // Specialization identities are host-only and restored at installation;
    // they are deliberately absent from the serialized .tic payload.
    if (ckd->arch() != arch) {
      return nullptr;
    }
    return ckd;
  };

  // Deployment caches are application-local. Do not mirror their
  // serialized bytes across separately owned Programs and directories.
  const bool deployment = kernel_key.front() == 'U';
  if (!deployment) {
    if (auto cached_bytes = InprocDiskMirror::get(kernel_key)) {
      std::istringstream iss(*cached_bytes, std::ios::in | std::ios::binary);
      if (auto ckd = deserialize_from(iss)) {
        if (size)
          *size = cached_bytes->size();
        return ckd;
      }
      // Fall through to disk on corrupt mirror bytes.
    }
  }

  const auto filename = make_filename(kernel_key);
  const auto path = std::filesystem::u8path(filename);
  std::string bytes;
  if (!private_cache::directory(path.parent_path()) ||
      !private_cache::inspect(path, false, false, &bytes) ||
      !private_cache::local_record(path, bytes, false))
    return nullptr;
  const auto stored_size = bytes.size();
  if (deployment) {
    constexpr size_t digest_size = 64;
    if (bytes.size() < digest_size)
      return nullptr;
    const auto length = bytes.size() - digest_size;
    if (deployment_digest(kernel_key, std::string_view(bytes).substr(0, length)) !=
        std::string_view(bytes).substr(length))
      return nullptr;
    bytes.resize(length);
    if (!unpack_deployment_entry(bytes))
      return nullptr;
  }

  std::istringstream iss(bytes, std::ios::in | std::ios::binary);
  auto ckd = deserialize_from(iss);
  if (ckd == nullptr) {
    TI_DEBUG("Load cache file {} failed or is corrupt", filename);
    return nullptr;
  }
  if (size)
    *size = stored_size;
  // Only cache well-formed bytes so that mirror hits are always valid.
  if (!deployment)
    InprocDiskMirror::put(kernel_key, std::move(bytes));
  return ckd;
}

namespace {

std::size_t persist_kernel(const std::string &filename,
                           const std::string &kernel_key,
                           const CompiledKernelData &compiled) {
  TI_COMPILE_PROFILER("cpp.compile.cache.publish");
  std::ostringstream stream(std::ios::out | std::ios::binary);
  if (compiled.dump(stream) != CompiledKernelData::Err::kNoError) {
    return 0;
  }
  auto bytes = stream.str();
  const bool deployment = kernel_key.front() == 'U';
  if (deployment) {
    pack_deployment_entry(bytes);
    bytes += deployment_digest(kernel_key, bytes);
  }
  const auto destination = std::filesystem::u8path(filename);
  std::error_code error;
  if (!private_cache::admissible(filename, true) ||
      !private_cache::local_record(destination, bytes, true))
    return 0;
  static std::atomic<std::uint64_t> sequence{0};
  std::string temporary;
  do {
    temporary = filename + "." + std::to_string(PID::get_pid()) + "." +
                std::to_string(sequence.fetch_add(1)) + ".tmp";
    // Reserve a unique name, including against leftovers from a prior PID.
  } while (taichi::path_exists(temporary));
  if (!taichi::try_lock_with_file(temporary)) {
    TI_WARN("Cannot create offline-cache temporary file {}", temporary);
    return 0;
  }
  auto cleanup = make_cleanup([&] {
    std::error_code ignored;
    std::filesystem::remove(std::filesystem::u8path(temporary), ignored);
  });
  {
    if (!private_cache::inspect(std::filesystem::u8path(temporary), false, false))
      return 0;
    std::ofstream file(std::filesystem::u8path(temporary),
                        std::ios::out | std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    file.close();
    if (!file) {
      TI_WARN("Cannot write offline-cache artifact {}", temporary);
      return 0;
    }
  }
#ifdef TI_PLATFORM_WINDOWS
  if (!MoveFileExW(std::filesystem::u8path(temporary).c_str(), destination.c_str(),
                   MOVEFILE_REPLACE_EXISTING)) {
    error = std::error_code(GetLastError(), std::system_category());
  }
#else
  std::filesystem::rename(std::filesystem::u8path(temporary), destination, error);
#endif
  if (error) {
    TI_WARN("Cannot publish offline-cache artifact {}: {}",
            destination.u8string(), error.message());
    return 0;
  }
  const auto size = bytes.size();
  if (!deployment)
    InprocDiskMirror::put(kernel_key, std::move(bytes));
  return size;
}

}  // namespace

CacheData::CacheMode KernelCompilationManager::get_cache_mode(
    bool offline_cache,
    const Kernel &kernel_def) {
  return offline_cache && kernel_def.has_persistent_cache_source()
             ? CacheData::MemAndDiskCache
             : CacheData::MemCache;
}

}  // namespace taichi::lang
