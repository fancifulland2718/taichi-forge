#include "gtest/gtest.h"

#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"

namespace taichi::lang {
namespace {

// Evaluate only the integer index expressions produced by pointer lowering.
// This does not execute a kernel or stand in for the CPU backend tests.
int evaluate_index(Stmt *value, int argument) {
  if (auto *constant = value->cast<ConstStmt>()) {
    return constant->val.val_int32();
  }
  if (value->is<ArgLoadStmt>()) {
    return argument;
  }
  auto *binary = value->as<BinaryOpStmt>();
  const int left = evaluate_index(binary->lhs, argument);
  const int right = evaluate_index(binary->rhs, argument);
  if (binary->op_type == BinaryOpType::div) {
    return left / right;
  }
  EXPECT_EQ(binary->op_type, BinaryOpType::mod);
  return left % right;
}

TEST(CpuArrayComponentIndex, MatrixCoordinatesSurvivePointerFusion) {
  for (bool cpu_layouts : {false, true}) {
    Block root;
    auto &types = TypeFactory::get_instance();
    auto *tensor = types.get_tensor_type({2, 3}, PrimitiveType::i32);
    auto *descriptor = types.get_ndarray_struct_type(tensor, 1, false);
    auto *base = root.push_back<ArgLoadStmt>(std::vector<int>{0}, descriptor,
                                           true, false, 0);
    auto *outer = root.push_back<ConstStmt>(TypedConstant(2));
    auto *origin = root.push_back<ExternalPtrStmt>(
        base, std::vector<Stmt *>{outer}, 1, std::vector<int>{2, 3});
    origin->ret_type = types.get_pointer_type(tensor);
    auto *offset = root.push_back<ArgLoadStmt>(std::vector<int>{1},
                                             PrimitiveType::i32, false, true, 0);
    auto *component = root.push_back<MatrixPtrStmt>(origin, offset);
    component->ret_type = types.get_pointer_type(PrimitiveType::i32);
    auto *load = root.push_back<GlobalLoadStmt>(component)->as<GlobalLoadStmt>();
    load->ret_type = PrimitiveType::i32;

    ASSERT_TRUE(irpass::scalarize(&root, false, false, cpu_layouts));
    auto *pointer = load->src->as<ExternalPtrStmt>();
    EXPECT_EQ(pointer->indices.front(), outer);
    if (!cpu_layouts) {
      // The existing path used by GPU lowering retains its flattened shape.
      EXPECT_EQ(pointer->element_shape, std::vector<int>{6});
      ASSERT_EQ(pointer->indices.size(), 2);
      EXPECT_EQ(pointer->indices.back(), offset);
      continue;
    }
    EXPECT_EQ(pointer->element_shape, (std::vector<int>{2, 3}));
    ASSERT_EQ(pointer->indices.size(), 3);
    const int expected_rows[] = {0, 0, 0, 1, 1, 1};
    const int expected_columns[] = {0, 1, 2, 0, 1, 2};
    for (int index = 0; index < 6; ++index) {
      EXPECT_EQ(evaluate_index(pointer->indices[1], index), expected_rows[index]);
      EXPECT_EQ(evaluate_index(pointer->indices[2], index), expected_columns[index]);
    }
  }
}

}  // namespace
}  // namespace taichi::lang
