#include "taichi/common/core.h"

#if defined(__GNUC__)
// Ensure we get the 64-bit variants of the CRT's file I/O calls
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#if !defined(_LARGEFILE64_SOURCE) && defined(TI_PLATFORM_LINUX)
// Only Linux has large file extension
#define _LARGEFILE64_SOURCE 1
#endif
#endif

#include "taichi/common/miniz.h"
#include "taichi/common/virtual_dir.h"

namespace taichi {

namespace zip {

inline std::string get_file_name_from_whole_path(const std::string &fn) {
  std::size_t start_index = 0;
  if (fn.rfind("/") != std::string::npos) {
    start_index = fn.rfind("/") + 1;
  }
  return std::string(fn.begin() + start_index, fn.end());
}

void write(std::string fn, const uint8 *data, std::size_t len) {
  mz_bool status;
  TI_ERROR_UNLESS(taichi::ends_with(fn, ".tcb.zip"),
                  "Filename must end with .tcb.zip");

  std::string fn_uncompressed = get_file_name_from_whole_path(fn);
  fn_uncompressed = std::string(fn_uncompressed.begin(),
                                fn_uncompressed.end() - 4);  // remove .zip
  std::remove(fn.c_str());

  auto s_pComment = "Taichi Binary File";

  status = mz_zip_add_mem_to_archive_file_in_place(
      fn.c_str(), fn_uncompressed.c_str(),
      reinterpret_cast<char *>(const_cast<uint8 *>(data)), len, s_pComment,
      (uint16)strlen(s_pComment), MZ_BEST_COMPRESSION);
  if (!status) {
    TI_ERROR("mz_zip_add_mem_to_archive_file_in_place failed!\n");
  }
}

void write(const std::string &fn, const std::string &data) {
  write(fn, reinterpret_cast<const uint8 *>(data.c_str()), data.size() + 1);
}

std::vector<uint8> read(const std::string fn, bool verbose) {
  TI_ERROR_UNLESS(taichi::ends_with(fn, ".tcb.zip"),
                  "Filename must end with .tcb.zip");

  auto archive = io::VirtualDir::open(fn);
  auto name = get_file_name_from_whole_path(fn);
  name.resize(name.size() - 4);
  std::vector<uint8> bytes;
  if (!archive || !archive->load_file(name, bytes))
    return {};
  if (verbose)
    TI_TRACE("Extracted {} bytes from {}", bytes.size(), fn);
  return bytes;
}

}  // namespace zip

}  // namespace taichi
