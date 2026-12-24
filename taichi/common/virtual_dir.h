#pragma once
#include <functional>
#include "taichi/common/core.h"

namespace taichi {
namespace io {

// A universal filesystem interface for read-only access.
struct TI_DLL_EXPORT VirtualDir {
  virtual ~VirtualDir() {
  }

  // Open a virtual directory based on what `path` points to. Zip files and
  // filesystem directories are supported.
  static std::unique_ptr<VirtualDir> open(const std::string &path);
  static std::unique_ptr<VirtualDir> open(const std::string &path,
                                          std::string &reason);
  // Owns a copy of the compressed source. Entries are decompressed and CRC
  // checked on load_file(), so malformed unused payloads do not fail open().
  static std::unique_ptr<VirtualDir> from_zip(const void *data, size_t size);
  static std::unique_ptr<VirtualDir> from_zip(const void *data, size_t size,
                                              uint64_t expansion_budget);
  static std::unique_ptr<VirtualDir> from_fs_dir(const std::string &base_dir);

  // Get the `size` of the file at `path` in the virtual directory. Returns
  // false when the file doesn't exist.
  virtual bool get_file_size(const std::string &path, size_t &size) const = 0;
  // Load the first `size` bytes from the file at `path` in the virtual
  // directory. Returns the number of bytes read. Returns 0 if the file doesn't
  // exist.
  virtual size_t load_file(const std::string &path,
                           void *data,
                           size_t size) const = 0;

  // An owned archive is a snapshot; a filesystem directory may change after
  // opening. Consumers may reuse verified metadata only within this lifetime.
  virtual bool is_immutable() const {
    return false;
  }

  // Acquire storage only after archive admission. The callback must not
  // reenter the directory. Callers publish the buffer only on success.
  using Allocate = std::function<void *(size_t)>;
  virtual bool load_full(const std::string &path, const Allocate &allocate) const {
    size_t size;
    if (!get_file_size(path, size))
      return false;
    void *dst = allocate(size);
    return (dst || !size) && load_file(path, dst, size) == size;
  }

  template <typename T>
  bool load_file(const std::string &path, std::vector<T> &data) const {
    std::vector<T> result;
    if (!load_full(path, [&](size_t size) -> void * {
          if (size % sizeof(T))
            return nullptr;
          result.resize(size / sizeof(T));
          return result.data();
        }))
      return false;
    data.swap(result);
    return true;
  }
};

}  // namespace io
}  // namespace taichi
