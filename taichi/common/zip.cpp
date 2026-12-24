#include "taichi/common/zip.h"
#include "taichi/common/archive_limits.h"
#include "taichi/common/miniz.h"

namespace taichi {
namespace zip {

bool ZipArchive::try_from_bytes(const void *data, size_t size, ZipArchive &ar) {
  if (!data || !size || size > kMaxInput)
    return false;
  mz_zip_archive zip{};
  if (!mz_zip_reader_init_mem(&zip, data, size,
                              MZ_ZIP_FLAG_DO_NOT_SORT_CENTRAL_DIRECTORY))
    return false;
  std::unique_ptr<mz_zip_archive, decltype(&mz_zip_reader_end)> guard(
      &zip, mz_zip_reader_end);
  ZipArchive result;
  uint64_t remaining = kMaxExpanded;
  for (mz_uint i = 0; i < mz_zip_reader_get_num_files(&zip); ++i) {
    mz_zip_archive_file_stat stat;
    if (!mz_zip_reader_file_stat(&zip, i, &stat) ||
        !admit_member(stat.m_comp_size, stat.m_uncomp_size, size, remaining))
      return false;
    auto [it, inserted] = result.file_dict.try_emplace(stat.m_filename);
    if (!inserted)
      return false;
    auto &bytes = it->second;
    bytes.resize(static_cast<size_t>(stat.m_uncomp_size));
    if (!mz_zip_reader_extract_to_mem(&zip, i, bytes.data(), bytes.size(), 0))
      return false;
  }
  ar = std::move(result);
  return true;
}

}  // namespace zip
}  // namespace taichi
