#include "gtest/gtest.h"

#include "taichi/analysis/offline_cache_util.h"
#include "taichi/program/callable.h"
#define TI_RUNTIME_HOST
#include "taichi/program/context.h"
#undef TI_RUNTIME_HOST
#include "taichi/program/launch_context_builder.h"

namespace taichi::lang {
namespace {

void prepare_array(CallableBase &callable,
                   Arch arch,
                   int rank,
                   std::vector<int> element_shape = {}) {
  auto &types = TypeFactory::get_instance();
  std::vector<AbstractDictionaryMember> members;
  const int mode_slot = TypeFactory::affine_mode_pos_in_ndarray(rank);
  for (int slot = 0; slot <= mode_slot; ++slot) {
    members.push_back({PrimitiveType::i32, std::to_string(slot), 4u * slot});
  }
  const std::size_t pointer_offset = ((4 * (mode_slot + 1) + 7) / 8) * 8;
  auto *shape = types.get_struct_type(members);
  auto *array = types.get_struct_type(
      {{shape, "shape", 0},
       {types.get_pointer_type(PrimitiveType::i32), "data", pointer_offset}});
  callable.args_type = types.get_struct_type({{array, "array", 0}})->as<StructType>();
  callable.args_size = pointer_offset + 8;
  callable.arch = arch;
  callable.nested_parameters[{0}] = CallableBase::Parameter(
      PrimitiveType::i32, true, false, 0, rank + element_shape.size(),
      element_shape);
}

TEST(FortranArrayBinding, RebindingRefreshesPhysicalLayout) {
  for (auto arch : {Arch::x64, Arch::arm64}) {
    CallableBase callable;
    prepare_array(callable, arch, 2);
    LaunchContextBuilder builder(&callable);
    std::int32_t first[12]{}, second[12]{};
    const auto address = reinterpret_cast<std::uintptr_t>(first);
    builder.set_arg_external_array_with_shape({0}, address, sizeof(first), {3, 4});
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 2}), 16);
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 3}), 4);
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 4}), 0);

    builder.set_arg_external_array_fortran({0}, address, sizeof(first), {3, 4});
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 2}), 4);
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 3}), 12);
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 4}),
              TypeFactory::NDARRAY_LAYOUT_FORTRAN_CPU);
    EXPECT_EQ(builder.array_ptrs.at({0, TypeFactory::DATA_PTR_POS_IN_NDARRAY}), first);
    EXPECT_TRUE(builder.dense_storage_ptrs.empty());

    builder.set_arg_external_array_with_shape(
        {0}, reinterpret_cast<std::uintptr_t>(second), sizeof(second), {2, 6});
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 2}), 24);
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 3}), 4);
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 4}), 0);
    EXPECT_EQ(builder.array_ptrs.at({0, TypeFactory::DATA_PTR_POS_IN_NDARRAY}), second);
  }
}

TEST(FortranArrayBinding, TensorComponentsDoNotScaleOuterStride) {
  for (const auto &element_shape : {std::vector<int>{2}, std::vector<int>{2, 3}}) {
    CallableBase callable;
    prepare_array(callable, Arch::x64, 1, element_shape);
    LaunchContextBuilder builder(&callable);
    std::int32_t values[24]{};
    builder.set_arg_external_array_fortran(
        {0}, reinterpret_cast<std::uintptr_t>(values), sizeof(values), {4});
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 0}), 4);
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 1}), 4);
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 2}),
              TypeFactory::NDARRAY_LAYOUT_FORTRAN_CPU);
  }
}

TEST(FortranArrayBinding, InvalidBindingPreservesExistingInvocation) {
  CallableBase callable;
  prepare_array(callable, Arch::x64, 1, {2, 3});
  LaunchContextBuilder builder(&callable);
  std::int32_t values[24]{};
  const auto address = reinterpret_cast<std::uintptr_t>(values);
  builder.set_arg_external_array_fortran({0}, address, sizeof(values), {4});
  EXPECT_THROW(builder.set_arg_external_array_fortran({0}, 0, 4, {4}), std::string);
  EXPECT_THROW(builder.set_arg_external_array_fortran({0}, 0, 96, {-1}), std::string);
  EXPECT_THROW(builder.set_arg_external_array_fortran({0}, 0, 96, {4, 6}), std::string);
  EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 0}), 4);
  EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 2}),
            TypeFactory::NDARRAY_LAYOUT_FORTRAN_CPU);
  EXPECT_EQ(builder.array_ptrs.at({0, TypeFactory::DATA_PTR_POS_IN_NDARRAY}), values);
  builder.set_arg_external_array_fortran({0}, address, sizeof(values), {2});
  EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 0}), 2);
}

TEST(FortranArrayBinding, NonCpuBindingsKeepTheirExistingContract) {
  for (auto arch : {Arch::cuda, Arch::vulkan}) {
    CallableBase callable;
    prepare_array(callable, arch, 2);
    LaunchContextBuilder builder(&callable);
    builder.set_arg_external_array_with_shape({0}, 0, 48, {3, 4});
    EXPECT_THROW(builder.set_arg_external_array_fortran({0}, 0, 48, {3, 4}),
                 std::string);
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 2}), 16);
    EXPECT_EQ(builder.get_struct_arg<int32>({0, 0, 4}), 0);
  }
}

TEST(FortranArrayBinding, OnlyCpuCacheShardsChange) {
  EXPECT_EQ(offline_cache_schema_version(Arch::cuda), kOfflineCacheSchemaVersion);
  EXPECT_EQ(offline_cache_schema_version(Arch::vulkan), kOfflineCacheSchemaVersion);
  EXPECT_GT(offline_cache_schema_version(Arch::x64), kOfflineCacheSchemaVersion);
  EXPECT_EQ(offline_cache_schema_version(Arch::x64),
            offline_cache_schema_version(Arch::arm64));
}

}  // namespace
}  // namespace taichi::lang
