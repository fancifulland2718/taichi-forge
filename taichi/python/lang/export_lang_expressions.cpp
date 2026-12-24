#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "taichi/ir/snode.h"
#include "taichi/struct/dense_snode_schema.h"
#include "taichi/common/commit_hash.h"
#include "taichi/common/runtime_contract.h"
#include "taichi/aot/argpack_layout.h"
#include "taichi/rhi/cuda/cuda_capability.h"
#include "pybind11/functional.h"
#include "pybind11/pybind11.h"
#include "pybind11/eigen.h"
#include "pybind11/numpy.h"
#include "fp16.h"

#include "taichi/ir/expression_ops.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/ir/statements.h"
#include "taichi/analysis/offline_cache_util.h"
#include "taichi/program/graph_builder.h"
#include "taichi/program/graph_kernel_composer.h"
#include "taichi/program/graph_value_program.h"
#include "taichi/program/graph_value_fusion.h"
#include "taichi/program/cuda_scan_capture.h"
#include "taichi/program/cuda_cublaslt_capture.h"
#include "taichi/program/cuda_cutensor_capture.h"
#include "taichi/program/cuda_cusparselt_capture.h"
#include "taichi/program/cuda_cudss_capture.h"
#include "taichi/runtime/cuda/cudss_plan.h"
#include "taichi/program/extension.h"
#include "taichi/program/kernel_compile_request.h"
#include "taichi/program/ndarray.h"
#include "taichi/program/prepared_primitive.h"
#include "taichi/runtime/native_operation_registry.h"
#include "taichi/program/matrix.h"
#include "taichi/program/runtime_statistics.h"
#include "taichi/program/storage_view.h"
#include "taichi/python/export_storage_view.h"
#include "taichi/python/export_vulkan_ray_program.h"
#include "taichi/python/export_torch_cuda.h"
#include "taichi/python/export_torch_vulkan.h"
#include "taichi/python/export_external_cuda_call.h"
#include "taichi/program/vulkan_ray_program.h"
#include "taichi/python/export.h"
#include "taichi/math/svd.h"
#include "taichi/system/timeline.h"
#include "taichi/system/profiler_annotation.h"
#include "taichi/util/environ_config.h"
#include "taichi/codegen/spirv/spv_stats.h"
#include "taichi/python/snode_registry.h"
#include "taichi/aot/graph_data.h"
#include "taichi/runtime/gfx/runtime.h"
#include "taichi/runtime/gfx/graph_recording.h"
#include "taichi/ir/mesh.h"

#include "taichi/program/kernel_profiler.h"
#include "taichi/python/lang/export_lang_bindings.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_expressions(py::module &m) {
  py::class_<Expr> expr(m, "Expr");
  expr.def("_snode_retired", [](const Expr &value) {
        return value.is<FieldExpression>() &&
               value.cast<FieldExpression>()->snode_retired;
      })
      .def("snode", &Expr::snode, py::return_value_policy::reference)
      .def("is_external_tensor_expr",
           [](Expr *expr) { return expr->is<ExternalTensorExpression>(); })
      .def("is_index_expr",
           [](Expr *expr) { return expr->is<IndexExpression>(); })
      .def("is_primal",
           [](Expr *expr) {
             return expr->cast<FieldExpression>()->snode_grad_type ==
                    SNodeGradType::kPrimal;
           })
      .def("is_lvalue", [](Expr *expr) { return expr->expr->is_lvalue(); })
      .def("set_dbg_info", &Expr::set_dbg_info)
      .def("get_dbg_info", [](Expr *expr) { return expr->expr->dbg_info; })
      .def("set_name",
           [&](Expr *expr, std::string na) {
             expr->cast<FieldExpression>()->name = na;
           })
      .def("set_grad_type",
           [&](Expr *expr, SNodeGradType t) {
             expr->cast<FieldExpression>()->snode_grad_type = t;
           })
      .def("set_adjoint", &Expr::set_adjoint)
      .def("set_adjoint_checkbit", &Expr::set_adjoint_checkbit)
      .def("set_dual", &Expr::set_dual)
      .def("set_dynamic_index_stride",
           [&](Expr *expr, int dynamic_index_stride) {
             auto matrix_field = expr->cast<MatrixFieldExpression>();
             matrix_field->dynamic_indexable = true;
             matrix_field->dynamic_index_stride = dynamic_index_stride;
           })
      .def("get_dynamic_indexable",
           [&](Expr *expr) -> bool {
             return expr->cast<MatrixFieldExpression>()->dynamic_indexable;
           })
      .def("get_dynamic_index_stride",
           [&](Expr *expr) -> int {
             return expr->cast<MatrixFieldExpression>()->dynamic_index_stride;
           })
      .def(
          "get_dt",
          [&](Expr *expr) -> const Type * {
            return expr->cast<FieldExpression>()->dt;
          },
          py::return_value_policy::reference)
      .def("get_ret_type", &Expr::get_ret_type)
      .def("get_rvalue_type",
           [](Expr *expr) { return expr->get_rvalue_type(); })
      .def("is_tensor",
           [](Expr *expr) { return expr->get_rvalue_type()->is<TensorType>(); })
      .def("is_struct",
           [](Expr *expr) { return expr->get_rvalue_type()->is<StructType>(); })
      .def("get_shape",
           [](Expr *expr) -> std::optional<std::vector<int>> {
             auto tensor_type = expr->get_rvalue_type()->cast<TensorType>();
             if (tensor_type) {
               return std::optional<std::vector<int>>(tensor_type->get_shape());
             }
             return std::nullopt;
           })
      .def("type_check", &Expr::type_check)
      .def("get_expr_name",
           [](Expr *expr) { return expr->cast<FieldExpression>()->name; })
      .def("get_raw_address", [](Expr *expr) { return (uint64)expr; })
      .def("get_underlying_ptr_address", [](Expr *e) {
        // The reason that there are both get_raw_address() and
        // get_underlying_ptr_address() is that Expr itself is mostly wrapper
        // around its underlying |expr| (of type Expression). Expr |e| can be
        // temporary, while the underlying |expr| is mostly persistent.
        //
        // Same get_raw_address() implies that get_underlying_ptr_address() are
        // also the same. The reverse is not true.
        return (uint64)e->expr.get();
      });

  py::class_<ExprGroup>(m, "ExprGroup")
      .def(py::init<>())
      .def("size", [](ExprGroup *eg) { return eg->exprs.size(); })
      .def("push_back", &ExprGroup::push_back);

  py::class_<Stmt>(m, "Stmt");  // NOLINT(bugprone-unused-raii)

  m.def("insert_internal_func_call", [&](Operation *op, const ExprGroup &args) {
    return Expr::make<InternalFuncCallExpression>(op, args.exprs);
  });

  m.def("insert_materialized_internal_func_call",
        [&](Operation *op, const ExprGroup &args) {
          return Expr::make<InternalFuncCallExpression>(op, args.exprs, true);
        });

  m.def("make_get_element_expr",
        Expr::make<GetElementExpression, const Expr &, std::vector<int>,
                   const DebugInfo &>);

  m.def("value_cast", static_cast<Expr (*)(const Expr &expr, DataType)>(cast));
  m.def("bits_cast",
        static_cast<Expr (*)(const Expr &expr, DataType)>(bit_cast));

  m.def("expr_atomic_add", [&](const Expr &a, const Expr &b) {
    return Expr::make<AtomicOpExpression>(AtomicOpType::add, a, b);
  });

  m.def("expr_atomic_sub", [&](const Expr &a, const Expr &b) {
    return Expr::make<AtomicOpExpression>(AtomicOpType::sub, a, b);
  });

  m.def("expr_atomic_min", [&](const Expr &a, const Expr &b) {
    return Expr::make<AtomicOpExpression>(AtomicOpType::min, a, b);
  });

  m.def("expr_atomic_max", [&](const Expr &a, const Expr &b) {
    return Expr::make<AtomicOpExpression>(AtomicOpType::max, a, b);
  });

  m.def("expr_atomic_bit_and", [&](const Expr &a, const Expr &b) {
    return Expr::make<AtomicOpExpression>(AtomicOpType::bit_and, a, b);
  });

  m.def("expr_atomic_bit_or", [&](const Expr &a, const Expr &b) {
    return Expr::make<AtomicOpExpression>(AtomicOpType::bit_or, a, b);
  });

  m.def("expr_atomic_bit_xor", [&](const Expr &a, const Expr &b) {
    return Expr::make<AtomicOpExpression>(AtomicOpType::bit_xor, a, b);
  });

  m.def("expr_atomic_mul", [&](const Expr &a, const Expr &b) {
    return Expr::make<AtomicOpExpression>(AtomicOpType::mul, a, b);
  });

  m.def("expr_assume_in_range", assume_range);

  m.def("expr_loop_unique", loop_unique);

  m.def("expr_field", expr_field);

  m.def("expr_matrix_field", expr_matrix_field);

#define DEFINE_EXPRESSION_OP(x) m.def("expr_" #x, expr_##x);

  DEFINE_EXPRESSION_OP(neg)
  DEFINE_EXPRESSION_OP(sqrt)
  DEFINE_EXPRESSION_OP(round)
  DEFINE_EXPRESSION_OP(floor)
  DEFINE_EXPRESSION_OP(frexp)
  DEFINE_EXPRESSION_OP(ceil)
  DEFINE_EXPRESSION_OP(abs)
  DEFINE_EXPRESSION_OP(sin)
  DEFINE_EXPRESSION_OP(asin)
  DEFINE_EXPRESSION_OP(cos)
  DEFINE_EXPRESSION_OP(acos)
  DEFINE_EXPRESSION_OP(tan)
  DEFINE_EXPRESSION_OP(tanh)
  DEFINE_EXPRESSION_OP(inv)
  DEFINE_EXPRESSION_OP(rcp)
  DEFINE_EXPRESSION_OP(rsqrt)
  DEFINE_EXPRESSION_OP(exp)
  DEFINE_EXPRESSION_OP(log)
  DEFINE_EXPRESSION_OP(popcnt)
  DEFINE_EXPRESSION_OP(clz)

  DEFINE_EXPRESSION_OP(select)
  DEFINE_EXPRESSION_OP(ifte)

  DEFINE_EXPRESSION_OP(cmp_le)
  DEFINE_EXPRESSION_OP(cmp_lt)
  DEFINE_EXPRESSION_OP(cmp_ge)
  DEFINE_EXPRESSION_OP(cmp_gt)
  DEFINE_EXPRESSION_OP(cmp_ne)
  DEFINE_EXPRESSION_OP(cmp_eq)

  DEFINE_EXPRESSION_OP(bit_and)
  DEFINE_EXPRESSION_OP(bit_or)
  DEFINE_EXPRESSION_OP(bit_xor)
  DEFINE_EXPRESSION_OP(bit_shl)
  DEFINE_EXPRESSION_OP(bit_shr)
  DEFINE_EXPRESSION_OP(bit_sar)
  DEFINE_EXPRESSION_OP(bit_not)

  DEFINE_EXPRESSION_OP(logic_not)
  DEFINE_EXPRESSION_OP(logical_and)
  DEFINE_EXPRESSION_OP(logical_or)

  DEFINE_EXPRESSION_OP(add)
  DEFINE_EXPRESSION_OP(sub)
  DEFINE_EXPRESSION_OP(mul)
  DEFINE_EXPRESSION_OP(div)
  DEFINE_EXPRESSION_OP(truediv)
  DEFINE_EXPRESSION_OP(floordiv)
  DEFINE_EXPRESSION_OP(mod)
  DEFINE_EXPRESSION_OP(max)
  DEFINE_EXPRESSION_OP(min)
  DEFINE_EXPRESSION_OP(atan2)
  DEFINE_EXPRESSION_OP(pow)

#undef DEFINE_EXPRESSION_OP

  m.def("make_global_load_stmt", Stmt::make<GlobalLoadStmt, Stmt *>);
  m.def("make_global_store_stmt", Stmt::make<GlobalStoreStmt, Stmt *, Stmt *>);
  m.def("make_frontend_assign_stmt",
        Stmt::make<FrontendAssignStmt, const Expr &, const Expr &,
                   const DebugInfo &>);

  m.def("make_arg_load_expr",
        Expr::make<ArgLoadExpression, const std::vector<int> &,
                   const DataType &, bool, bool, int, const DebugInfo &>,
        "arg_id"_a, "dt"_a, "is_ptr"_a = false, "create_load"_a = true,
        "arg_depth"_a = 0, "dbg_info"_a = DebugInfo());

  m.def("make_reference",
        Expr::make<ReferenceExpression, const Expr &, const DebugInfo &>);

  m.def("make_dynamic_shared_ptr_expr",
        [](int allocation_id, DataType dtype, const ExprGroup &shape,
           const Expr &offset, const DebugInfo &info) {
          return Expr::make<DynamicSharedPtrExpression>(allocation_id, dtype, shape, offset, info);
        });

  m.def(
      "make_external_tensor_expr",
      [](const DataType &dt, int ndim, const std::vector<int> &arg_id,
         bool needs_grad, int arg_depth, const BoundaryMode &boundary,
         bool runtime_affine) {
        return Expr::make<ExternalTensorExpression>(
            dt, ndim, arg_id, needs_grad, arg_depth, boundary,
            /*byte_offset=*/0, /*byte_stride=*/0, runtime_affine);
      },
      "dt"_a, "ndim"_a, "arg_id"_a, "needs_grad"_a, "arg_depth"_a,
      "boundary"_a, "runtime_affine"_a = true);
  m.def("make_external_tensor_strided_expr",
        Expr::make<ExternalTensorExpression, const DataType &, int,
                   const std::vector<int> &, bool, int, const BoundaryMode &,
                   std::size_t, std::size_t>);
  m.def("make_external_tensor_member_expr",
        [](const Expr &expr, const DataType &dt, std::size_t byte_offset,
           std::size_t byte_stride) {
          TI_ASSERT(expr.is<ExternalTensorExpression>());
          auto external_tensor_expr = expr.cast<ExternalTensorExpression>();
          return Expr::make<ExternalTensorExpression>(
              dt, external_tensor_expr->ndim, external_tensor_expr->arg_id,
              external_tensor_expr->needs_grad,
              external_tensor_expr->arg_depth, external_tensor_expr->boundary,
              byte_offset, byte_stride,
              external_tensor_expr->runtime_affine);
        });

  m.def("make_external_tensor_grad_expr",
        Expr::make<ExternalTensorExpression, Expr *>);

  m.def("make_rand_expr",
        Expr::make<RandExpression, const DataType &, const DebugInfo &>);

  m.def("make_const_expr_bool",
        Expr::make<ConstExpression, const DataType &, uint1>);

  m.def("make_const_expr_int",
        Expr::make<ConstExpression, const DataType &, int64>);

  m.def("make_const_expr_fp",
        Expr::make<ConstExpression, const DataType &, float64>);

  m.def("make_texture_ptr_expr",
        Expr::make<TexturePtrExpression, const std::vector<int> &, int, int,
                   const DebugInfo &>);
  m.def("make_texture_collection_ptr_expr",
        Expr::make<TexturePtrExpression, const std::vector<int> &, int, int,
                   int, const Expr &, const DebugInfo &>);
  m.def("make_rw_texture_ptr_expr",
        Expr::make<TexturePtrExpression, const std::vector<int> &, int, int,
                   const BufferFormat &, int, const DebugInfo &>);
  m.def("make_acceleration_structure_ptr_expr",
        Expr::make<AccelerationStructurePtrExpression,
                   const std::vector<int> &, int, const DebugInfo &, bool>,
        py::arg("arg_id"), py::arg("arg_depth"), py::arg("dbg_info"),
        py::arg("portable_capture") = false);

  auto &&texture =
      py::enum_<TextureOpType>(m, "TextureOpType", py::arithmetic());
  for (int t = 0; t <= (int)TextureOpType::kSampleCompare; t++)
    texture.value(texture_op_type_name(TextureOpType(t)).c_str(),
                  TextureOpType(t));
  texture.export_values();

  auto &&bin = py::enum_<BinaryOpType>(m, "BinaryOpType", py::arithmetic());
  for (int t = 0; t <= (int)BinaryOpType::undefined; t++)
    bin.value(binary_op_type_name(BinaryOpType(t)).c_str(), BinaryOpType(t));
  bin.export_values();
  m.def("make_binary_op_expr",
        Expr::make<BinaryOpExpression, const BinaryOpType &, const Expr &,
                   const Expr &>);

  auto &&unary = py::enum_<UnaryOpType>(m, "UnaryOpType", py::arithmetic());
  for (int t = 0; t <= (int)UnaryOpType::undefined; t++)
    unary.value(unary_op_type_name(UnaryOpType(t)).c_str(), UnaryOpType(t));
  unary.export_values();
  m.def("make_unary_op_expr",
        Expr::make<UnaryOpExpression, const UnaryOpType &, const Expr &>);
#define PER_TYPE(x)                                                  \
  m.attr(("DataType_" + data_type_name(PrimitiveType::x)).c_str()) = \
      PrimitiveType::x;
#include "taichi/inc/data_type.inc.h"
#undef PER_TYPE

  m.def("data_type_size", data_type_size);
  m.def("data_type_alignment", data_type_alignment);
  m.def("data_type_struct_members", [](DataType dt) {
    std::vector<std::pair<std::string, DataType>> members;
    for (const auto &member : dt->as<StructType>()->elements()) {
      members.emplace_back(member.name, DataType(member.type));
    }
    return members;
  });
  m.def("data_type_element_offset",
        [](DataType dt, const std::vector<int> &indices) {
          return dt.ptr_removed()->as<StructType>()->get_element_offset(indices);
        });
  m.def("is_quant", is_quant);
  m.def("is_integral", is_integral);
  m.def("is_signed", is_signed);
  m.def("is_real", is_real);
  m.def("is_unsigned", is_unsigned);
  m.def("is_tensor", is_tensor);

  m.def("data_type_name", data_type_name);

  m.def(
      "subscript_with_multiple_indices",
      Expr::make<IndexExpression, const Expr &, const std::vector<ExprGroup> &,
                 const std::vector<int> &, const DebugInfo &>);

  m.def("get_external_tensor_element_dim", [](const Expr &expr) {
    TI_ASSERT(expr.is<ExternalTensorExpression>());
    // FIXME: no need to make it negative since we don't support SOA
    auto dtype = expr.cast<ExternalTensorExpression>()->dt;
    return dtype->is<TensorType>()
               ? -dtype->cast<TensorType>()->get_shape().size()
               : 0;
  });

  m.def("get_external_tensor_needs_grad", [](const Expr &expr) {
    TI_ASSERT(expr.is<ExternalTensorExpression>());
    return expr.cast<ExternalTensorExpression>()->needs_grad;
  });

  m.def("get_external_tensor_arg_id", [](const Expr &expr) {
    TI_ASSERT(expr.is<ExternalTensorExpression>());
    return expr.cast<ExternalTensorExpression>()->arg_id;
  });

  m.def("get_external_tensor_element_type", [](const Expr &expr) {
    TI_ASSERT(expr.is<ExternalTensorExpression>());
    auto external_tensor_expr = expr.cast<ExternalTensorExpression>();
    return external_tensor_expr->dt;
  });

  m.def("get_external_tensor_element_shape", [](const Expr &expr) {
    TI_ASSERT(expr.is<ExternalTensorExpression>());
    auto external_tensor_expr = expr.cast<ExternalTensorExpression>();
    return external_tensor_expr->dt.get_shape();
  });

  m.def("get_external_tensor_dim", [](const Expr &expr) {
    if (expr.is<ExternalTensorExpression>()) {
      return expr.cast<ExternalTensorExpression>()->ndim;
    } else if (expr.is<TexturePtrExpression>()) {
      return expr.cast<TexturePtrExpression>()->num_dims;
    } else {
      TI_ASSERT(false);
      return 0;
    }
  });

  m.def("get_external_tensor_shape_along_axis",
        Expr::make<ExternalTensorShapeAlongAxisExpression, const Expr &, int,
                   const DebugInfo &>);

  m.def("get_external_tensor_real_func_args",
        [](const Expr &expr, const DebugInfo &dbg_info = DebugInfo()) {
          TI_ASSERT(expr.is<ExternalTensorExpression>());
          auto external_tensor_expr = expr.cast<ExternalTensorExpression>();

          std::vector<Expr> args;
          for (int i = 0; i < external_tensor_expr->ndim; i++) {
            args.push_back(Expr::make<ExternalTensorShapeAlongAxisExpression>(
                expr, i, expr->dbg_info));
            args.back()->type_check(nullptr);
          }
          for (int i = 0; i < external_tensor_expr->ndim; i++) {
            args.push_back(Expr::make<GetElementExpression>(
                expr,
                std::vector<int>{
                    TypeFactory::SHAPE_POS_IN_NDARRAY,
                    TypeFactory::stride_pos_in_ndarray(
                        external_tensor_expr->ndim, i)},
                dbg_info));
            args.back()->type_check(nullptr);
          }
          args.push_back(Expr::make<GetElementExpression>(
              expr,
              std::vector<int>{
                  TypeFactory::SHAPE_POS_IN_NDARRAY,
                  TypeFactory::affine_mode_pos_in_ndarray(
                      external_tensor_expr->ndim)},
              dbg_info));
          args.back()->type_check(nullptr);

          args.push_back(Expr::make<ExternalTensorBasePtrExpression>(
              expr, /*is_grad=*/false, dbg_info));
          args.back()->type_check(nullptr);

          if (external_tensor_expr->needs_grad) {
            args.push_back(Expr::make<ExternalTensorBasePtrExpression>(
                expr, /*is_grad=*/true, dbg_info));
            args.back()->type_check(nullptr);
          }

          return args;
        });

  // Mesh related.
  m.def("get_relation_size", [](mesh::MeshPtr mesh_ptr, const Expr &mesh_idx,
                                mesh::MeshElementType to_type,
                                const DebugInfo &dbg_info = DebugInfo()) {
    return Expr::make<MeshRelationAccessExpression>(
        mesh_ptr.ptr.get(), mesh_idx, to_type, dbg_info);
  });

  m.def("get_relation_access",
        [](mesh::MeshPtr mesh_ptr, const Expr &mesh_idx,
           mesh::MeshElementType to_type, const Expr &neighbor_idx,
           const DebugInfo &dbg_info = DebugInfo()) {
          return Expr::make<MeshRelationAccessExpression>(
              mesh_ptr.ptr.get(), mesh_idx, to_type, neighbor_idx, dbg_info);
        });
}

}  // namespace taichi::lang_bindings
