#include <algorithm>
#include <memory>

#include "gtest/gtest.h"

#include "taichi/analysis/graph_kernel_metadata.h"
#include "taichi/ir/statements.h"

namespace taichi::lang {
namespace {

Stmt *array_element(Block &root, int argument, Stmt *index = nullptr) {
  auto *base = root.push_back<ArgLoadStmt>(
      std::vector<int>{argument}, PrimitiveType::i32, true, false, 0);
  if (index == nullptr) {
    index = root.push_back<ConstStmt>(TypedConstant(0));
  }
  return root.push_back<ExternalPtrStmt>(base, std::vector<Stmt *>{index},
                                        false, BoundaryMode::kUnsafe);
}

void expect_effect(const GraphKernelMetadata &metadata,
                   int argument,
                   const std::string &access) {
  auto found = std::find_if(metadata.effects.begin(), metadata.effects.end(),
                             [&](const auto &effect) {
                               return effect.resource_kind == "argument" &&
                                      effect.arg_id == std::vector<int>{argument};
                             });
  ASSERT_NE(found, metadata.effects.end());
  EXPECT_EQ(found->access, access);
  EXPECT_FALSE(found->is_grad);
}

TEST(GraphKernelMetadata, ReturningReadHasCompleteMemoryEffects) {
  Block root;
  auto *load = root.push_back<GlobalLoadStmt>(array_element(root, 0));
  root.push_back<ReturnStmt>(load);
  const auto metadata =
      analyze_graph_kernel_metadata(&root, AutodiffMode::kNone, true);
  ASSERT_TRUE(metadata.available);
  EXPECT_FALSE(metadata.opaque);
  expect_effect(metadata, 0, "read");
  EXPECT_FALSE(metadata.elementwise);
  EXPECT_EQ(metadata.blocker, "callable_boundary");
  EXPECT_TRUE(metadata.synchronization);
}

TEST(GraphKernelMetadata, ReturningWriterIsNotMisclassifiedAsReadOnly) {
  Block root;
  auto *pointer = array_element(root, 0);
  auto *one = root.push_back<ConstStmt>(TypedConstant(1));
  root.push_back<GlobalStoreStmt>(pointer, one);
  auto *load = root.push_back<GlobalLoadStmt>(pointer);
  root.push_back<ReturnStmt>(load);
  const auto metadata =
      analyze_graph_kernel_metadata(&root, AutodiffMode::kNone, true);
  EXPECT_FALSE(metadata.opaque);
  expect_effect(metadata, 0, "read_write");
  EXPECT_FALSE(metadata.elementwise);
  EXPECT_EQ(metadata.blocker, "callable_boundary");
}

TEST(GraphKernelMetadata, ReturningAtomicRetainsItsWriteEffect) {
  Block root;
  auto *pointer = array_element(root, 0);
  auto *one = root.push_back<ConstStmt>(TypedConstant(1));
  auto *previous = root.push_back<AtomicOpStmt>(AtomicOpType::add, pointer, one);
  root.push_back<ReturnStmt>(previous);
  const auto metadata =
      analyze_graph_kernel_metadata(&root, AutodiffMode::kNone, true);
  EXPECT_FALSE(metadata.opaque);
  expect_effect(metadata, 0, "atomic");
  EXPECT_TRUE(metadata.synchronization);
  EXPECT_FALSE(metadata.elementwise);
}

TEST(GraphKernelMetadata, AssertionRetainsEffectsAndBlocksComposition) {
  Block root;
  auto *load = root.push_back<GlobalLoadStmt>(array_element(root, 0));
  auto *condition = root.push_back<ConstStmt>(TypedConstant(1));
  root.push_back<AssertStmt>(condition, "value {}", std::vector<Stmt *>{load});
  root.push_back<GlobalStoreStmt>(array_element(root, 1), load);
  const auto metadata =
      analyze_graph_kernel_metadata(&root, AutodiffMode::kNone, false);
  EXPECT_FALSE(metadata.opaque);
  expect_effect(metadata, 0, "read");
  expect_effect(metadata, 1, "write");
  EXPECT_FALSE(metadata.elementwise);
  EXPECT_TRUE(metadata.synchronization);
  EXPECT_NE(std::find(metadata.side_effects.begin(), metadata.side_effects.end(),
                      "assert"),
            metadata.side_effects.end());
}

TEST(GraphKernelMetadata, UnknownEffectsRemainOpaqueWithReturn) {
  Block root;
  auto *random = root.push_back<RandStmt>(PrimitiveType::i32);
  root.push_back<ReturnStmt>(random);
  const auto metadata =
      analyze_graph_kernel_metadata(&root, AutodiffMode::kNone, true);
  EXPECT_TRUE(metadata.opaque);
  EXPECT_FALSE(metadata.elementwise);
}

TEST(GraphKernelMetadata, NestedAssertionKeepsLoopEffectsButNotFusion) {
  for (bool with_assertion : {false, true}) {
    Block root;
    auto *begin = root.push_back<ConstStmt>(TypedConstant(0));
    auto *end = root.push_back<ConstStmt>(TypedConstant(8));
    auto *loop = root.push_back<RangeForStmt>(
        begin, end, std::make_unique<Block>(), false, 1, 0, false)
                     ->as<RangeForStmt>();
    auto &body = *loop->body;
    auto *index = body.push_back<LoopIndexStmt>(loop, 0);
    auto *load = body.push_back<GlobalLoadStmt>(array_element(body, 0, index));
    if (with_assertion) {
      auto *condition = body.push_back<ConstStmt>(TypedConstant(1));
      auto *branch = body.push_back<IfStmt>(condition)->as<IfStmt>();
      auto assertions = std::make_unique<Block>();
      assertions->push_back<AssertStmt>(condition, "value {}",
                                       std::vector<Stmt *>{load});
      branch->set_true_statements(std::move(assertions));
    }
    body.push_back<GlobalStoreStmt>(array_element(body, 1, index), load);
    const auto metadata =
        analyze_graph_kernel_metadata(&root, AutodiffMode::kNone, false);
    EXPECT_FALSE(metadata.opaque);
    expect_effect(metadata, 0, "read");
    expect_effect(metadata, 1, "write");
    EXPECT_EQ(metadata.elementwise, !with_assertion);
    EXPECT_EQ(metadata.synchronization, with_assertion);
  }
}

TEST(GraphKernelMetadata, AutodiffBoundaryRemainsConservative) {
  Block root;
  auto *load = root.push_back<GlobalLoadStmt>(array_element(root, 0));
  root.push_back<ReturnStmt>(load);
  for (auto mode : {AutodiffMode::kForward, AutodiffMode::kReverse}) {
    const auto metadata = analyze_graph_kernel_metadata(&root, mode, true);
    EXPECT_TRUE(metadata.opaque);
    EXPECT_EQ(metadata.blocker, "callable_boundary");
  }
}

TEST(GraphKernelMetadata, CpuAutodiffSeparatesPrimalAndGradientEffects) {
  Block root;
  root.push_back<GlobalLoadStmt>(array_element(root, 0));
  auto *gradient = array_element(root, 0)->cast<ExternalPtrStmt>();
  gradient->is_grad = true;
  auto *one = root.push_back<ConstStmt>(TypedConstant(1));
  root.push_back<GlobalStoreStmt>(gradient, one);
  auto *stack = root.push_back<AdStackAllocaStmt>(PrimitiveType::i32, 8);
  root.push_back<AdStackPushStmt>(stack, one);
  root.push_back<AdStackAccAdjointStmt>(stack, one);
  auto *top = root.push_back<AdStackLoadTopStmt>(stack, true);
  root.push_back<GlobalLoadStmt>(top);
  root.push_back<AdStackPopStmt>(stack);
  for (auto mode : {AutodiffMode::kForward, AutodiffMode::kReverse}) {
    const auto metadata = analyze_graph_kernel_metadata(&root, mode, false, true);
    EXPECT_FALSE(metadata.opaque);
    EXPECT_TRUE(metadata.synchronization);
    EXPECT_FALSE(metadata.elementwise);
    EXPECT_EQ(metadata.blocker, "callable_boundary");
    ASSERT_EQ(metadata.effects.size(), 2);
    for (const auto &effect : metadata.effects) {
      EXPECT_EQ(effect.resource_kind, "argument");
      EXPECT_EQ(effect.arg_id, std::vector<int>{0});
      EXPECT_EQ(effect.access, effect.is_grad ? "write" : "read");
    }
  }
}

TEST(GraphKernelMetadata, CpuAutodiffDoesNotHideUnknownSideEffects) {
  Block root;
  root.push_back<GlobalLoadStmt>(array_element(root, 0));
  root.push_back<RandStmt>(PrimitiveType::f32);
  const auto metadata =
      analyze_graph_kernel_metadata(&root, AutodiffMode::kReverse, false, true);
  EXPECT_TRUE(metadata.opaque);
  EXPECT_TRUE(metadata.synchronization);
  EXPECT_FALSE(metadata.elementwise);
}

}  // namespace
}  // namespace taichi::lang
