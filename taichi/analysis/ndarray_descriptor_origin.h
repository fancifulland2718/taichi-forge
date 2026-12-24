#pragma once

#include <map>

#include "taichi/ir/statements.h"
#include "taichi/program/callable.h"

namespace taichi::lang::irpass::analysis {

// Match the same recursive leaf order as LLVM set_struct_to_buffer. Logical
// parameter indices cannot index FuncCallStmt::args after tensor/record and
// ndarray descriptors have been flattened.
inline bool flattened_argument_leaves(
    const Type *type, const std::vector<Stmt *> &args, std::size_t &offset,
    std::vector<int> path, std::map<std::vector<int>, Stmt *> &leaves) {
  if (auto *structure = type->cast<StructType>()) {
    for (int index = 0; index < structure->elements().size(); ++index) {
      auto child = path;
      child.push_back(index);
      if (!flattened_argument_leaves(structure->elements()[index].type, args,
                                    offset, std::move(child), leaves))
        return false;
    }
    return true;
  }
  if (auto *tensor = type->cast<TensorType>()) {
    for (int index = 0; index < tensor->get_num_elements(); ++index) {
      auto child = path;
      child.push_back(index);
      if (!flattened_argument_leaves(tensor->get_element_type(), args, offset,
                                    std::move(child), leaves))
        return false;
    }
    return true;
  }
  if ((!type->is<PrimitiveType>() && !type->is<PointerType>()) ||
      offset >= args.size() || (const Type *)args[offset]->ret_type != type)
    return false;
  leaves.emplace(std::move(path), args[offset++]);
  return true;
}

inline const Type *ndarray_descriptor_before_scalarization(
    const CallableBase::Parameter &parameter) {
  auto type = parameter.get_dtype();
  // Array scalarization retains the original tensor element type in ArgLoad.
  if (parameter.element_shape.empty())
    return type;
  auto *element = type->as<StructType>()
                      ->get_element_type({TypeFactory::DATA_PTR_POS_IN_NDARRAY})
                      ->as<PointerType>()->get_pointee_type();
  auto &factory = TypeFactory::get_instance();
  return factory.get_ndarray_struct_type(
      factory.get_tensor_type(parameter.element_shape, element),
      parameter.total_dim - parameter.element_shape.size(), parameter.needs_grad);
}

// A native SPIR-V call carries the entire descriptor in one operand.
// Layout analysis and code generation must agree on the origin and type.
inline bool whole_ndarray_argument(const CallableBase::Parameter &parameter,
                                   const ArgLoadStmt *source) {
  return source && source->is_ptr && !source->create_load &&
         !source->arg_id.empty() && source->ret_type.is_pointer() &&
         (source->ret_type.ptr_removed() == parameter.get_dtype() ||
          (const Type *)source->ret_type.ptr_removed() ==
              ndarray_descriptor_before_scalarization(parameter));
}

// An expanded array ABI carries its shape, strides, affine
// flag and data/gradient addresses. Recover a single descriptor only when all
// of those fields provably belong to the same source argument.
template <typename Leaf>
bool forwarded_ndarray(const CallableBase::Parameter &parameter, Leaf leaf,
                       ExternalTensorBasePtrStmt *&pointer,
                       ExternalTensorBasePtrStmt *&gradient) {
  const int ndim = parameter.total_dim - parameter.element_shape.size();
  Stmt *data = leaf({TypeFactory::DATA_PTR_POS_IN_NDARRAY});
  pointer = data ? data->cast<ExternalTensorBasePtrStmt>() : nullptr;
  if (!pointer || pointer->is_grad)
    return false;
  const auto &origin = pointer->arg_id;
  const auto scalarized_type = parameter.get_dtype();
  const auto *tensor_type = ndarray_descriptor_before_scalarization(parameter);
  bool valid = true;
  for (int axis = 0; axis < TypeFactory::ndarray_shape_member_count(ndim); ++axis) {
    Stmt *value = leaf({TypeFactory::SHAPE_POS_IN_NDARRAY, axis});
    if (ndim == 0) {
      auto *padding = value ? value->cast<ConstStmt>() : nullptr;
      valid &= padding && padding->val.val_int() == 0;
    } else {
      auto *shape = value ? value->cast<ExternalTensorShapeAlongAxisStmt>() : nullptr;
      valid &= shape && shape->arg_id == origin && shape->axis == axis;
    }
  }
  for (int field = TypeFactory::ndarray_shape_member_count(ndim);
       field <= TypeFactory::affine_mode_pos_in_ndarray(ndim); ++field) {
    Stmt *value = leaf({TypeFactory::SHAPE_POS_IN_NDARRAY, field});
    auto *member = value ? value->cast<GetElementStmt>() : nullptr;
    auto *source = member ? member->src->cast<ArgLoadStmt>() : nullptr;
    valid &= member && !member->is_ptr && source && source->is_ptr &&
             !source->create_load && source->arg_id == origin &&
             (source->ret_type.ptr_removed() == scalarized_type ||
              (const Type *)source->ret_type.ptr_removed() == tensor_type) &&
             member->index == std::vector<int>{TypeFactory::SHAPE_POS_IN_NDARRAY, field};
  }
  gradient = nullptr;
  if (parameter.needs_grad) {
    Stmt *value = leaf({TypeFactory::GRAD_PTR_POS_IN_NDARRAY});
    gradient = value ? value->cast<ExternalTensorBasePtrStmt>() : nullptr;
    valid &= gradient && gradient->is_grad && gradient->arg_id == origin;
  }
  return valid;
}

}  // namespace taichi::lang::irpass::analysis
