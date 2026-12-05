#include "gtest/gtest.h"

#include "taichi/ir/analysis.h"
#include "taichi/ir/statements.h"
#include "taichi/program/callable.h"

namespace taichi::lang {
namespace {

struct TestCallable final : Callable {
  std::string get_name() const override {
    return "cpu_array_alias";
  }
};

TEST(CpuArrayAlias, ParameterIdentityDoesNotProveSeparateStorage) {
  using irpass::analysis::alias_analysis;
  for (const auto arch : {Arch::x64, Arch::arm64, Arch::cuda, Arch::vulkan}) {
    TestCallable callable;
    callable.arch = arch;
    Block root(&callable);
    auto &types = TypeFactory::get_instance();
    auto *descriptor = types.get_ndarray_struct_type(PrimitiveType::i32, 1, false);
    auto *first = root.push_back<ArgLoadStmt>(std::vector<int>{0}, descriptor,
                                            true, false, 0);
    auto *second = root.push_back<ArgLoadStmt>(std::vector<int>{1}, descriptor,
                                             true, false, 0);
    auto *zero = root.push_back<ConstStmt>(TypedConstant(0));
    auto *one = root.push_back<ConstStmt>(TypedConstant(1));
    auto external = [&](Stmt *base, Stmt *index) {
      auto *pointer = root.push_back<ExternalPtrStmt>(
          base, std::vector<Stmt *>{index}, 1, std::vector<int>{});
      pointer->ret_type = types.get_pointer_type(PrimitiveType::i32);
      return pointer->as<ExternalPtrStmt>();
    };
    auto *a = external(first, zero);
    auto *b = external(second, one);
    const auto expected = arch_is_cpu(arch) ? AliasResult::uncertain
                                           : AliasResult::different;
    EXPECT_EQ(alias_analysis(a, b), expected);
    EXPECT_EQ(alias_analysis(b, a), expected);
    // Precise reasoning within one descriptor remains available.
    EXPECT_EQ(alias_analysis(a, external(first, zero)), AliasResult::same);
    EXPECT_EQ(alias_analysis(a, external(first, one)), AliasResult::different);

    auto *base = root.push_back<ExternalTensorBasePtrStmt>(
        std::vector<int>{0}, false);
    EXPECT_EQ(alias_analysis(base, b), expected);
    EXPECT_EQ(alias_analysis(b, base), expected);

    auto *tensor = types.get_tensor_type({2}, PrimitiveType::i32);
    a->ret_type = types.get_pointer_type(tensor);
    a->element_shape = {2};
    auto *component = root.push_back<MatrixPtrStmt>(a, zero);
    component->ret_type = types.get_pointer_type(PrimitiveType::i32);
    EXPECT_EQ(alias_analysis(component, b), expected);
    EXPECT_EQ(alias_analysis(b, component), expected);
  }
}

TEST(CpuArrayAlias, DetachedOffloadRetainsItsTarget) {
  using irpass::analysis::alias_analysis;
  for (const auto arch : {Arch::x64, Arch::arm64, Arch::cuda, Arch::vulkan}) {
    // Match task codegen: a cloned offload in a block without a Callable owner.
    Block root;
    auto *task = root.push_back<OffloadedStmt>(OffloadedStmt::TaskType::serial,
                                              arch, nullptr);
    auto &body = *task->as<OffloadedStmt>()->body;
    auto &types = TypeFactory::get_instance();
    auto *descriptor = types.get_ndarray_struct_type(PrimitiveType::i32, 1, false);
    auto *first = body.push_back<ArgLoadStmt>(std::vector<int>{0}, descriptor,
                                            true, false, 0);
    auto *second = body.push_back<ArgLoadStmt>(std::vector<int>{1}, descriptor,
                                             true, false, 0);
    auto *zero = body.push_back<ConstStmt>(TypedConstant(0));
    auto *scalar = body.push_back<ExternalPtrStmt>(
        first, std::vector<Stmt *>{zero}, 1, std::vector<int>{});
    auto *tensor = body.push_back<ExternalPtrStmt>(
        second, std::vector<Stmt *>{zero}, 1, std::vector<int>{2});
    scalar->ret_type = types.get_pointer_type(PrimitiveType::i32);
    tensor->ret_type = types.get_pointer_type(
        types.get_tensor_type({2}, PrimitiveType::i32));
    const auto expected = arch_is_cpu(arch) ? AliasResult::uncertain
                                           : AliasResult::different;
    EXPECT_EQ(alias_analysis(scalar, tensor), expected);
    EXPECT_EQ(alias_analysis(tensor, scalar), expected);
  }
}

}  // namespace
}  // namespace taichi::lang
