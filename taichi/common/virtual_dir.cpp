#include "taichi/common/virtual_dir.h"
#include "taichi/common/archive_limits.h"
#include "taichi/common/miniz.h"

#include <limits>
#include <filesystem>
#include <mutex>
#include <unordered_map>

namespace taichi {
namespace io {

struct FilesystemVirtualDir : public VirtualDir {
  std::string base_dir_;

  explicit FilesystemVirtualDir(const std::string &base_dir)
      : base_dir_(base_dir) {
  }

  static std::unique_ptr<VirtualDir> create(const std::string &base_dir) {
    // Deferred reads must not change target when the caller changes cwd.
    std::string base_dir2 = std::filesystem::absolute(
        base_dir.empty() ? "." : base_dir).lexically_normal().generic_string();
    if (base_dir2.back() != '/') base_dir2 += '/';

    return std::unique_ptr<VirtualDir>(new FilesystemVirtualDir(base_dir2));
  }

  bool get_file_size(const std::string &path, size_t &size) const override {
    std::fstream f(base_dir_ + path,
                   std::ios::in | std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
      return false;
    }
    size = f.tellg();
    return true;
  }
  size_t load_file(const std::string &path,
                   void *data,
                   size_t size) const override {
    std::fstream f(base_dir_ + path, std::ios::in | std::ios::binary);
    if (!f.is_open()) {
      return false;
    }

    f.read((char *)data, size);
    size_t n = f.gcount();
    return n;
  }
};
struct ZipArchiveVirtualDir : public VirtualDir {
  // Own compressed bytes, not an eagerly expanded copy of every entry. The
  // caller's .tcm buffer may be released immediately after from_zip().
  std::vector<uint8_t> bytes_;
  mutable uint64_t remaining_ = zip::kMaxExpanded;
  mutable mz_zip_archive archive_{};
  mutable std::mutex reader_mutex_;
  std::unordered_map<std::string, std::pair<mz_uint, size_t>> entries_;

  explicit ZipArchiveVirtualDir(std::vector<uint8_t> bytes)
      : bytes_(std::move(bytes)) {
  }
  bool is_immutable() const override {
    return true;
  }
  ~ZipArchiveVirtualDir() override {
    if (archive_.m_pState)
      mz_zip_reader_end(&archive_);
  }

  static std::unique_ptr<VirtualDir> create(const std::string &archive_path) {
    std::fstream f(archive_path,
                   std::ios::in | std::ios::binary | std::ios::ate);
    if (!f.is_open() || f.tellg() < 0 || uint64_t(f.tellg()) > zip::kMaxInput)
      return nullptr;
    std::vector<uint8_t> archive_data(static_cast<size_t>(f.tellg()));
    f.seekg(std::ios::beg);
    f.read((char *)archive_data.data(), archive_data.size());
    if (static_cast<size_t>(f.gcount()) != archive_data.size())
      return nullptr;
    return from_bytes(std::move(archive_data));
  }
  static std::unique_ptr<ZipArchiveVirtualDir> from_zip(const void *data, size_t size) {
    if (!data || !size || size > zip::kMaxInput)
      return nullptr;
    const auto *begin = static_cast<const uint8_t *>(data);
    return from_bytes(std::vector<uint8_t>(begin, begin + size));
  }
  static std::unique_ptr<ZipArchiveVirtualDir> from_bytes(std::vector<uint8_t> bytes) {
    auto dir = std::make_unique<ZipArchiveVirtualDir>(std::move(bytes));
    auto *archive = &dir->archive_;
    if (!mz_zip_reader_init_mem(archive, dir->bytes_.data(), dir->bytes_.size(),
                                MZ_ZIP_FLAG_DO_NOT_SORT_CENTRAL_DIRECTORY)) {
      return nullptr;
    }
    uint64_t available = zip::kMaxExpanded;
    dir->entries_.reserve(mz_zip_reader_get_num_files(archive));
    for (mz_uint i = 0; i < mz_zip_reader_get_num_files(archive); ++i) {
      if (mz_zip_reader_is_file_a_directory(archive, i))
        continue;
      mz_zip_archive_file_stat stat;
      if (!mz_zip_reader_file_stat(archive, i, &stat) ||
          !zip::admit_member(stat.m_comp_size, stat.m_uncomp_size,
                             dir->bytes_.size(), available))
        return nullptr;
      const auto length = mz_zip_reader_get_filename(archive, i, nullptr, 0);
      if (length == 0)
        return nullptr;
      std::string name(length, '\0');
      if (mz_zip_reader_get_filename(archive, i, name.data(), length) != length)
        return nullptr;
      name.resize(length - 1);
      if (!dir->entries_
               .emplace(std::move(name),
                        std::make_pair(i, size_t(stat.m_uncomp_size)))
               .second)
        return nullptr;
    }
    return dir;
  }

  bool get_file_size(const std::string &path, size_t &size) const override {
    auto it = entries_.find(path);
    if (it == entries_.end()) {
      return false;
    }

    size = it->second.second;
    return true;
  }
  bool load_full(const std::string &path, const Allocate &allocate) const override {
    auto it = entries_.find(path);
    if (it == entries_.end())
      return false;
    const auto [index, size] = it->second;
    std::lock_guard<std::mutex> lock(reader_mutex_);
    if (size > remaining_)
      return false;
    remaining_ -= size;
    auto *data = allocate(size);
    return (data || !size) &&
           mz_zip_reader_extract_to_mem(&archive_, index, data, size, 0);
  }

  size_t load_file(const std::string &path,
                   void *data,
                   size_t size) const override {
    auto it = entries_.find(path);
    if (it == entries_.end()) {
      return 0;
    }

    const size_t n = std::min(size, it->second.second);
    std::lock_guard<std::mutex> lock(reader_mutex_);
    // Prefix reads also inflate and verify the entire member.
    if (!n || !data || it->second.second > remaining_)
      return 0;
    remaining_ -= it->second.second;
    if (n == it->second.second) {
      return mz_zip_reader_extract_to_mem(&archive_, it->second.first, data, n,
                                          0)
                 ? n
                 : 0;
    }
    struct Prefix {
      void *data;
      size_t size;
      size_t limit;
    } prefix{data, n, it->second.second};
    // Preserve VirtualDir's prefix-read contract while checking the complete
    // entry's CRC. No temporary uncompressed entry buffer is retained.
    auto write = [](void *opaque, mz_uint64 offset, const void *src,
                    size_t count) -> size_t {
      auto &dst = *static_cast<Prefix *>(opaque);
      if (offset > dst.limit || count > dst.limit - size_t(offset))
        return 0;
      if (offset < dst.size) {
        std::memcpy(static_cast<uint8_t *>(dst.data) + size_t(offset), src,
                    std::min(count, dst.size - size_t(offset)));
      }
      return count;
    };
    return mz_zip_reader_extract_to_callback(&archive_, it->second.first, write,
                                             &prefix, 0)
               ? n
               : 0;
  }
};

std::unique_ptr<VirtualDir> VirtualDir::open(const std::string &path) {
  std::string reason;
  return open(path, reason);
}

std::unique_ptr<VirtualDir> VirtualDir::open(const std::string &path,
                                             std::string &reason) {
  reason.clear();
  std::error_code ec;
  const auto status = std::filesystem::status(path.empty() ? "." : path, ec);
  if (ec) {
    reason = "Cannot inspect AOT path '" + path + "': " + ec.message();
  } else if (std::filesystem::is_directory(status)) {
    return FilesystemVirtualDir::create(path);
  } else if (!std::filesystem::is_regular_file(status)) {
    reason = "AOT path is neither a directory nor a regular file: " + path;
  } else {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
      reason = "Cannot open AOT file for reading: " + path;
      return nullptr;
    }
    char magic[2];
    file.read(magic, sizeof(magic));
    if (file.bad()) {
      reason = "Failed to read AOT archive signature: " + path;
      return nullptr;
    }
    if (file.gcount() != sizeof(magic) || magic[0] != 'P' || magic[1] != 'K') {
      reason = "AOT file does not have a ZIP archive signature: " + path;
      return nullptr;
    }
    auto archive = ZipArchiveVirtualDir::create(path);
    if (archive)
      return archive;
    reason = "Cannot open AOT ZIP archive: " + path;
  }
  return nullptr;
}

std::unique_ptr<VirtualDir> VirtualDir::from_zip(const void *data,
                                                 size_t size) {
  return ZipArchiveVirtualDir::from_zip(data, size);
}
std::unique_ptr<VirtualDir> VirtualDir::from_zip(const void *data, size_t size,
                                                uint64_t expansion_budget) {
  auto result = ZipArchiveVirtualDir::from_zip(data, size);
  if (result)
    result->remaining_ = std::min(result->remaining_, expansion_budget);
  return result;
}
std::unique_ptr<VirtualDir> VirtualDir::from_fs_dir(
    const std::string &base_dir) {
  return FilesystemVirtualDir::create(base_dir);
}

}  // namespace io
}  // namespace taichi
