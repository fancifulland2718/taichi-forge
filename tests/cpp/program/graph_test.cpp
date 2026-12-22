#include "gtest/gtest.h"
#include "taichi/ir/ir_builder.h"
#include "taichi/ir/statements.h"
#include "taichi/inc/constants.h"
#include "taichi/program/program.h"
#include "tests/cpp/program/test_program.h"
#include "taichi/aot/graph_data.h"
#include "tests/cpp/ir/ndarray_kernel.h"
#include "taichi/program/graph_builder.h"
#ifdef TI_WITH_VULKAN
#include "taichi/rhi/vulkan/vulkan_loader.h"
#endif

using namespace taichi;
using namespace lang;

TEST(GraphTest, MaskedCudaEntrySignatures) {
  // A six-argument call alone also compiles with defaulted region bounds.
  // Require the exact member types, and call each out-of-line definition.
  using Graph = aot::CompiledGraph;
  using Args = std::unordered_map<std::string, aot::IValue>;
  using Legacy = bool (Graph::*)(const CompileConfig &, const Args &,
                                aot::CompiledGraphJITCache &, Ndarray *,
                                int, bool) const;
  using Region = bool (Graph::*)(const CompileConfig &, const Args &,
                                aot::CompiledGraphJITCache &, Ndarray *,
                                int, bool, std::size_t, std::size_t) const;
  Legacy legacy = &Graph::jit_run_bounded_cuda_masked_cached;
  Region region = &Graph::jit_run_bounded_cuda_masked_cached;
  const Graph graph{};
  const CompileConfig config{};
  aot::CompiledGraphJITCache cache;
  EXPECT_FALSE((graph.*legacy)(config, {}, cache, nullptr, 1, true));
  EXPECT_FALSE((graph.*region)(config, {}, cache, nullptr, 1, true, 0, 0));
}

TEST(GraphTest, TextureArgChannelAffectsEquality) {
  auto r32 = aot::Arg{
      aot::ArgKind::kRWTexture, "tex", PrimitiveType::f32, 1, {2, 2}};
  auto rgba32 = aot::Arg{
      aot::ArgKind::kRWTexture, "tex", PrimitiveType::f32, 4, {2, 2}};
  auto r32_again = aot::Arg{
      aot::ArgKind::kRWTexture, "tex", PrimitiveType::f32, 1, {2, 2}};

  EXPECT_EQ(r32, r32_again);
  EXPECT_NE(r32, rgba32);
  EXPECT_EQ(r32.field_dim, 0);
  EXPECT_EQ(r32.num_channels, 1);
}

#ifdef TI_WITH_VULKAN
TEST(GraphTest, SimpleGraphRun) {
  // Otherwise will segfault on macOS VM,
  // where Vulkan is installed but no devices are present
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }
  TestProgram test_prog;
  test_prog.setup(Arch::vulkan);

  const int size = 10;

  auto ker1 = setup_kernel1(test_prog.prog());
  auto ker2 = setup_kernel2(test_prog.prog());

  auto g_builder = std::make_unique<GraphBuilder>();
  auto seq = g_builder->seq();
  auto arr_arg = aot::Arg{aot::ArgKind::kNdarray, "arr", PrimitiveType::i32, 1};
  seq->dispatch(ker1.get(), {arr_arg});
  seq->dispatch(ker2.get(), {arr_arg, aot::Arg{
                                          aot::ArgKind::kScalar,
                                          "x",
                                          PrimitiveType::i32,
                                      }});

  auto g = g_builder->compile();

  auto *array = test_prog.prog()->create_ndarray(PrimitiveType::i32, {size});
  array->write_int({0}, 2);
  array->write_int({2}, 40);
  std::unordered_map<std::string, aot::IValue> args;
  args.insert({"arr", aot::IValue::create(*array)});
  args.insert({"x", aot::IValue::create<int>(2)});

  g->jit_run(test_prog.prog()->compile_config(), args);
  test_prog.prog()->synchronize();
  EXPECT_EQ(array->read_int({0}), 2);
  EXPECT_EQ(array->read_int({1}), 2);
  EXPECT_EQ(array->read_int({2}), 42);
  test_prog.prog()->delete_ndarray(array);
}
#endif
