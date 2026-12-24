#pragma once

#include "external/PicoSHA2/picosha2.h"
#ifdef TI_WITH_LLVM
#include "llvm/Config/llvm-config.h"
#endif
#ifdef TI_PLATFORM_WINDOWS
#include <sddl.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace taichi::lang::private_cache {
namespace fs = std::filesystem;

#ifdef TI_PLATFORM_WINDOWS
inline bool private_acl(HANDLE file, bool ancestor) {
  HANDLE token;
  if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
    return false;
  auto close = make_cleanup([&] { CloseHandle(token); });
  alignas(TOKEN_USER) BYTE buffer[sizeof(TOKEN_USER) + SECURITY_MAX_SID_SIZE];
  DWORD size;
  if (!GetTokenInformation(token, TokenUser, buffer, sizeof(buffer), &size))
    return false;
  auto trusted = [&](PSID sid) {
    return sid && (EqualSid(sid, reinterpret_cast<TOKEN_USER *>(buffer)->User.Sid) ||
                   IsWellKnownSid(sid, WinLocalSystemSid) ||
                   IsWellKnownSid(sid, WinBuiltinAdministratorsSid));
  };
  PSID owner = nullptr;
  PACL acl = nullptr;
  // Avoid a heap-allocated descriptor and the provider dispatch in
  // GetSecurityInfo for every path component. Large ACLs still use their full
  // descriptor; never make a decision on a truncated buffer.
  alignas(SECURITY_DESCRIPTOR) BYTE local[2048];
  std::vector<BYTE> large;
  PSECURITY_DESCRIPTOR descriptor = local;
  const auto fields = OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION;
  if (!GetKernelObjectSecurity(file, fields, descriptor, sizeof(local), &size)) {
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || size > (1u << 20))
      return false;
    large.resize(size);
    descriptor = large.data();
    if (!GetKernelObjectSecurity(file, fields, descriptor, DWORD(large.size()), &size))
      return false;
  }
  BOOL present, defaulted;
  if (!GetSecurityDescriptorOwner(descriptor, &owner, &defaulted) ||
      !GetSecurityDescriptorDacl(descriptor, &present, &acl, &defaulted) ||
      !present)
    return false;
  if (!trusted(owner)) {
    // Windows system volume roots commonly belong to TrustedInstaller.
    PSID installer = nullptr;
    if (!ancestor || !ConvertStringSidToSidW(
            L"S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",
            &installer))
      return false;
    auto free_sid = make_cleanup([&] { LocalFree(installer); });
    if (!owner || !EqualSid(owner, installer))
      return false;
  }
  if (!acl || !IsValidAcl(acl))
    return false;
  const DWORD writes = DELETE | WRITE_DAC | WRITE_OWNER | FILE_DELETE_CHILD |
                       GENERIC_ALL | GENERIC_WRITE | FILE_WRITE_ATTRIBUTES |
                       FILE_WRITE_EA | (ancestor ? 0 : FILE_WRITE_DATA | FILE_APPEND_DATA);
  for (DWORD i = 0; i < acl->AceCount; ++i) {
    void *raw;
    if (!GetAce(acl, i, &raw))
      return false;
    auto *ace = static_cast<ACCESS_ALLOWED_ACE *>(raw);
    if ((ace->Header.AceFlags & INHERIT_ONLY_ACE) ||
        ace->Header.AceType == ACCESS_DENIED_ACE_TYPE)
      continue;
    if (ace->Header.AceType != ACCESS_ALLOWED_ACE_TYPE ||
        ((ace->Mask & writes) && !trusted(&ace->SidStart)))
      return false;
  }
  return true;
}
#endif

// Inspect the open object, then read that same object without reopening.
inline bool inspect(const fs::path &path, bool dir, bool ancestor,
                    std::string *bytes = nullptr, bool missing_ok = false) {
  constexpr uint64_t limit = 512ull << 20;
#ifdef TI_PLATFORM_WINDOWS
  HANDLE file = CreateFileW(path.c_str(), READ_CONTROL | FILE_READ_ATTRIBUTES |
                            (bytes ? GENERIC_READ : 0),
                            FILE_SHARE_READ | FILE_SHARE_DELETE | (dir ? FILE_SHARE_WRITE : 0),
                            nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT |
                            FILE_FLAG_BACKUP_SEMANTICS, nullptr);
  if (file == INVALID_HANDLE_VALUE)
    return missing_ok && GetLastError() == ERROR_FILE_NOT_FOUND;
  auto close = make_cleanup([&] { CloseHandle(file); });
  BY_HANDLE_FILE_INFORMATION info{};
  if (!GetFileInformationByHandle(file, &info) ||
      (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
      bool(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != dir ||
      (!dir && (info.nNumberOfLinks != 1 || GetFileType(file) != FILE_TYPE_DISK)) ||
      !private_acl(file, ancestor))
    return false;
  if (!bytes)
    return true;
  if (info.nFileSizeHigh || info.nFileSizeLow > limit)
    return false;
  bytes->resize(info.nFileSizeLow);
  DWORD count;
  return ReadFile(file, bytes->data(), info.nFileSizeLow, &count, nullptr) &&
         count == bytes->size();
#else
  int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW |
                              O_NONBLOCK | (dir ? O_DIRECTORY : 0));
  if (fd < 0)
    return missing_ok && errno == ENOENT;
  auto cleanup = make_cleanup([&] { close(fd); });
  struct stat s{};
  if (fstat(fd, &s) || (s.st_uid != geteuid() && !(ancestor && s.st_uid == 0)) ||
      (dir ? !S_ISDIR(s.st_mode) : !S_ISREG(s.st_mode) || s.st_nlink != 1) ||
      ((s.st_mode & 0022) && !(ancestor && (s.st_mode & S_ISVTX))))
    return false;
  if (!bytes)
    return true;
  if (s.st_size < 0 || uint64_t(s.st_size) > limit)
    return false;
  bytes->resize(s.st_size);
  for (size_t n = 0; n < bytes->size();) {
    ssize_t count = read(fd, bytes->data() + n, bytes->size() - n);
    if (count < 0 && errno == EINTR)
      continue;
    if (count <= 0)
      return false;
    n += count;
  }
  return true;
#endif
}

inline bool directory(const fs::path &dir, bool create = false,
                      const fs::path &checked = {}) {
  std::error_code ec;
  if (dir.empty())
    return false;
  auto path = fs::absolute(dir, ec);
  if (ec)
    return false;
  auto current = path.root_path();
#ifdef TI_PLATFORM_WINDOWS
  if (GetDriveTypeW(current.c_str()) != DRIVE_FIXED ||
      path.relative_path().native().find(L':') != std::wstring::npos)
    return false;
#endif
  // The receipt and artifact commonly share the same profile path. Reuse
  // ancestors only within this admission; always inspect each leaf directly.
  const bool same_root = checked.root_path() == current;
  if (!same_root && !inspect(current, true, true))
    return false;
  const auto relative = path.relative_path();
  for (auto it = relative.begin(); it != relative.end(); ++it) {
    const auto &part = *it;
    if (part.empty() || part == ".")
      continue;
    if (part == "..")
      return false;
    current /= part;
    if (std::next(it) != relative.end() && same_root && !checked.empty()) {
      auto suffix = checked.lexically_relative(current);
      if (!suffix.empty() && *suffix.begin() != "..")
        continue;
    }
    if (create && !fs::exists(current, ec)) {
#ifdef TI_PLATFORM_WINDOWS
      if (!CreateDirectoryW(current.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
        return false;
#else
      if (mkdir(current.c_str(), 0700) && errno != EEXIST)
        return false;
#endif
    }
    if (std::next(it) != relative.end() && !inspect(current, true, true))
      return false;
  }
  return inspect(current, true, false);
}

inline bool admissible(const std::string &filename, bool create = false) {
  auto path = fs::u8path(filename);
  return directory(path.parent_path(), create) &&
         inspect(path, false, false, nullptr, true);
}

// Local compiler receipts live outside the configurable cache. Never accept
// a downloaded manifest. The canonical name binds backend, schema and key.
inline bool local_record(const fs::path &artifact, const std::string &bytes,
                         bool publish) {
#ifdef TI_PLATFORM_WINDOWS
  const auto *home = _wgetenv(L"LOCALAPPDATA");
#else
  const auto *home = std::getenv("HOME");
#endif
  if (!home || !*home || !fs::path(home).is_absolute())
    return false;
  auto root = fs::path(home) / ".taichi-forge-local-builds";
  std::error_code ec;
  auto path = fs::absolute(artifact, ec);
  if (ec || !directory(root, publish, path.parent_path()) ||
      fs::equivalent(path.parent_path(), root, ec) || ec)
    return false;
  std::string identity = path.u8string() + ":" + std::to_string(bytes.size());
#ifdef TI_WITH_LLVM
  identity += ":" LLVM_VERSION_STRING;
#endif
  identity += ":" + picosha2::hash256_hex_string(bytes);
  auto record = root / picosha2::hash256_hex_string(identity);
  if (publish) {
#ifdef TI_PLATFORM_WINDOWS
    HANDLE file = CreateFileW(record.c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                              nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file != INVALID_HANDLE_VALUE)
      CloseHandle(file);
    else if (GetLastError() != ERROR_FILE_EXISTS)
      return false;
#else
    int fd = open(record.c_str(), O_WRONLY | O_EXCL | O_CREAT | O_CLOEXEC, 0600);
    if (fd >= 0)
      close(fd);
    else if (errno != EEXIST)
      return false;
#endif
  }
  return inspect(record, false, false);
}
}  // namespace taichi::lang::private_cache
