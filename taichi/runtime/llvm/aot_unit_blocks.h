#pragma once

#include <algorithm>
#include <cstring>
#include <unordered_map>

#include "taichi/aot/module_loader.h"
#include "taichi/common/virtual_dir.h"
#include "taichi/runtime/llvm/aot_artifact_integrity.h"

namespace taichi::lang::LLVM {

// Both archive kinds use the same physical blocks. The unified catalog
// already maps symbols to digests. Device archives include the symbol suffix
// in each row so metadata.tcb and direct .bc files keep their normal names.
class AotUnitBlocks {
 public:
  void index(const liong::json::JsonValue &groups,
             const io::VirtualDir *device = nullptr) {
    if (!groups.is_arr())
      throw aot::ArtifactLoadError("Invalid LLVM unit block table");
    for (const auto &group : groups.elems()) {
      if (!group.is_arr() || group.size() < 2 || group.size() > 4)
        throw aot::ArtifactLoadError("Invalid LLVM unit block width");
      Block block;
      for (const auto &row : group.elems()) {
        if (!row.is_arr() || row.size() != (device ? 3 : 2))
          throw aot::ArtifactLoadError("Invalid LLVM unit block member");
        const auto &digest = hex_key(row[size_t(0)]);
        const auto &size = row[size_t(1)];
        auto key = device ? "definition_" + hex_key(row[size_t(2)]) + ".bc"
                          : digest;
        size_t unused;
        if (size.ty != liong::json::L_JSON_INT || size.num_int <= 0 ||
            static_cast<uint64_t>(size.num_int) > 512 * 1024 - block.total ||
            (device && device->get_file_size(key, unused)) ||
            !locations_.emplace(key, Location{blocks_.size(), block.sizes.size(),
                                              device ? digest : ""}).second)
          throw aot::ArtifactLoadError("Invalid LLVM unit block layout");
        if (block.sizes.empty())
          block.file = "unit_blocks/" + digest + ".bin";
        block.sizes.push_back(static_cast<size_t>(size.num_int));
        block.total += static_cast<size_t>(size.num_int);
      }
      blocks_.push_back(std::move(block));
    }
  }

  struct Location {
    size_t block;
    size_t lane;
    std::string checksum;
  };

  const Location *find(const std::string &key) const {
    auto it = locations_.find(key);
    return it == locations_.end() ? nullptr : &it->second;
  }

  size_t size(const Location &loc) const {
    return blocks_[loc.block].sizes[loc.lane];
  }

  std::string read(const io::VirtualDir &archive, const Location &loc) const {
    const auto &block = blocks_[loc.block];
    size_t length;
    if (!archive.get_file_size(block.file, length) || length != block.total)
      throw aot::ArtifactLoadError("Invalid LLVM unit block size");
    // Let the archive admit the full expansion before allocating the block.
    std::string bytes;
    if (!archive.load_full(block.file, [&](size_t size) -> void * {
          if (size != length)
            return nullptr;
          bytes.resize(size);
          return bytes.data();
        }) ||
        bytes.size() != length)
      throw aot::ArtifactLoadError("Incomplete LLVM unit block");
    std::string result;
    result.reserve(size(loc));
    constexpr size_t stripe = 1024;
    size_t cursor = 0;
    for (size_t offset = 0; cursor < length; offset += stripe) {
      for (size_t lane = 0; lane < block.sizes.size(); ++lane) {
        if (offset >= block.sizes[lane])
          continue;
        size_t span = std::min(stripe, block.sizes[lane] - offset);
        if (lane == loc.lane)
          result.append(bytes, cursor, span);
        cursor += span;
      }
    }
    if (!loc.checksum.empty() && aot_artifact_sha256(result) != loc.checksum)
      throw aot::ArtifactLoadError("Changed LLVM unit block member");
    return result;
  }

 private:
  static const std::string &hex_key(const liong::json::JsonValue &v) {
    if (v.ty != liong::json::L_JSON_STRING || v.str.size() != 64 ||
        v.str.find_first_not_of("0123456789abcdef") != std::string::npos)
      throw aot::ArtifactLoadError("Invalid LLVM unit block digest");
    return v.str;
  }
  struct Block {
    std::string file;
    std::vector<size_t> sizes;
    size_t total{0};
  };
  std::vector<Block> blocks_;
  std::unordered_map<std::string, Location> locations_;
};

class DeviceUnitDirectory final : public io::VirtualDir {
 public:
  DeviceUnitDirectory(std::shared_ptr<const io::VirtualDir> source,
                      const std::string &table)
      : source_(std::move(source)) {
    blocks_.index(liong::json::parse(table), source_.get());
  }

  bool is_immutable() const override {
    return source_->is_immutable();
  }

  bool get_file_size(const std::string &name, size_t &size) const override {
    if (auto *loc = blocks_.find(name)) {
      size = blocks_.size(*loc);
      return true;
    }
    return source_->get_file_size(name, size);
  }

  bool load_full(const std::string &name, const Allocate &allocate) const override {
    const auto *loc = blocks_.find(name);
    if (!loc)
      return source_->load_full(name, allocate);
    auto bytes = blocks_.read(*source_, *loc);
    void *dst = allocate(bytes.size());
    if (!dst)
      return false;
    std::memcpy(dst, bytes.data(), bytes.size());
    return true;
  }

  size_t load_file(const std::string &name, void *data, size_t size) const override {
    if (auto *loc = blocks_.find(name)) {
      auto bytes = blocks_.read(*source_, *loc);
      auto count = std::min(size, bytes.size());
      std::memcpy(data, bytes.data(), count);
      return count;
    }
    return source_->load_file(name, data, size);
  }

 private:
  std::shared_ptr<const io::VirtualDir> source_;
  AotUnitBlocks blocks_;
};

}  // namespace taichi::lang::LLVM
