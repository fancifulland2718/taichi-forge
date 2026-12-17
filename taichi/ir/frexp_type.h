#pragma once

#include "taichi/ir/type_factory.h"
#include "taichi/ir/type_utils.h"

namespace taichi::lang {

// Native backends address the two fields through a private result pointer.
inline DataType frexp_result_type(DataType scalar) {
  auto &factory = TypeFactory::get_instance();
  DataType record = factory.get_struct_type(
      {{scalar, "mantissa", 0},
       {PrimitiveType::i32, "exponent", size_t(data_type_size(scalar))}});
  record.set_is_pointer(true);
  return record;
}

}  // namespace taichi::lang
