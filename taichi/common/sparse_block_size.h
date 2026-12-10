#pragma once

namespace taichi::lang {

// The built-in block Cholesky and triangular solve kernels reserve storage
// for at most 12 rows. Scalar sparse systems use CSR.
constexpr bool supported_bsr_block_size(unsigned long long size) {
  return size >= 2 && size <= 12;
}

}  // namespace taichi::lang
