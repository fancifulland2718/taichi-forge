#include <algorithm>
#include <array>

#include "taichi/inc/constants.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/statements.h"
#include "taichi/transforms/scalar_pointer_lowerer.h"
#include "taichi/transforms/utils.h"

namespace taichi::lang {

ScalarPointerLowerer::ScalarPointerLowerer(SNode *leaf_snode,
                                           const std::vector<Stmt *> &indices,
                                           const SNodeOpType snode_op,
                                           const bool is_bit_vectorized,
                                           VecStatement *lowered)
    : indices_(indices),
      snode_op_(snode_op),
      is_bit_vectorized_(is_bit_vectorized),
      lowered_(lowered) {
  for (auto *s = leaf_snode; s != nullptr; s = s->parent) {
    snodes_.push_back(s);
  }
  // From root to leaf
  std::reverse(snodes_.begin(), snodes_.end());

  const int path_inc = (int)(snode_op_ != SNodeOpType::undefined);
  path_length_ = (int)snodes_.size() - 1 + path_inc;
}

void ScalarPointerLowerer::run() {
  std::array<int, taichi_max_num_indices> total_shape;
  total_shape.fill(1);
  for (const auto *s : snodes_) {
    for (int j = 0; j < taichi_max_num_indices; j++) {
      total_shape[j] *= s->extractors[j].shape;
    }
  }
  std::array<bool, taichi_max_num_indices> is_first_extraction;
  is_first_extraction.fill(true);

  if (path_length_ == 0)
    return;

  auto *leaf_snode = snodes_[path_length_ - 1];
  Stmt *last = lowered_->push_back<GetRootStmt>(snodes_[0]);
  // Split variable axes from the field inward, stopping at the node
  // addressed by this operation (which can itself be an ancestor).
  using AxisValues = std::array<Stmt *, taichi_max_num_indices>;
  std::vector<AxisValues> coordinates, extents;
  if (path_length_ > 2 && snodes_[1]->vulkan_runtime_block()) {
    coordinates.resize(path_length_, AxisValues{});
    extents.resize(path_length_, AxisValues{});
    for (int j = 0; j < (int)indices_.size(); ++j) {
      const int axis = leaf_snode->physical_index_position[j];
      const auto bit = 1u << axis;
      auto *value = indices_[j];
      bool varies = false;
      for (int i = 2; i < path_length_; ++i)
        varies |= (snodes_[i]->vulkan_runtime_axes & bit) != 0;
      if (!varies)
        continue;
      for (int i = path_length_ - 1; i >= 2; --i) {
        auto *node = snodes_[i];
        if (node->vulkan_runtime_axes & bit) {
          auto *index = lowered_->push_back<ConstStmt>(TypedConstant(axis));
          auto *size = lowered_->push_back<SNodeOpStmt>(
              SNodeOpType::length, node, last, index);
          extents[i][axis] = size;
          coordinates[i][axis] = lowered_->push_back<BinaryOpStmt>(
              BinaryOpType::mod, value, size);
          value = lowered_->push_back<BinaryOpStmt>(BinaryOpType::div, value, size);
        } else {
          const int size = node->extractors[axis].shape;
          coordinates[i][axis] = generate_mod(lowered_, value, size);
          value = generate_div(lowered_, value, size);
        }
      }
      coordinates[1][axis] = value;
    }
  }
  for (int i = 0; i < path_length_; i++) {
    auto *snode = snodes_[i];
    // TODO: Explain this condition
    if (is_bit_vectorized_ && (snode->type == SNodeType::quant_array) &&
        (i == path_length_ - 1) && (snodes_[i - 1]->type == SNodeType::dense)) {
      continue;
    }
    std::vector<Stmt *> lowered_indices;
    std::vector<int> strides;
    // extract lowered indices
    for (int k_ = 0; k_ < (int)indices_.size(); k_++) {
      int k = leaf_snode->physical_index_position[k_];
      if (!snode->extractors[k].active)
        continue;
      Stmt *extracted;
      const int prev = total_shape[k];
      total_shape[k] /= snode->extractors[k].shape;
      const int next = total_shape[k];
      // Upon first extraction on axis k, "indices_[k_]" is the user
      // coordinate on axis k and "prev" is the total shape of axis k.
      // Unless it is an invalid out-of-bound access, we can assume
      // "indices_[k_] < prev" so we don't need a mod here.
      if (!coordinates.empty() && coordinates[i][k]) {
        extracted = coordinates[i][k];
      } else {
        extracted = is_first_extraction[k]
                        ? indices_[k_]
                        : generate_mod(lowered_, indices_[k_], prev);
        extracted = generate_div(lowered_, extracted, next);
      }
      is_first_extraction[k] = false;
      lowered_indices.push_back(extracted);
      strides.push_back(snode->extractors[k].shape);
    }
    // The first axis never enters the row-major stride. For variable
    // inner axes preserve the pointer length queries through simplification
    // instead of folding the construction witness into a constant stride.
    if ((snode->vulkan_runtime_axes >> 1) && !lowered_indices.empty()) {
      Stmt *flat = lowered_indices.front();
      int pos = -1;
      for (int axis = 0; axis < taichi_max_num_indices; ++axis) {
        // The operands are compact, while extent slots and mask bits
        // use actual extractor axes (e.g. i,k or j,l).
        if (!snode->extractors[axis].active || ++pos == 0)
          continue;
        Stmt *extent;
        if (!extents.empty() && extents[i][axis]) {
          extent = extents[i][axis];
        } else if (snode->vulkan_runtime_axes & (1u << axis)) {
          auto *index = lowered_->push_back<ConstStmt>(TypedConstant(axis));
          extent = lowered_->push_back<SNodeOpStmt>(SNodeOpType::length, snode,
                                                   last, index);
        } else {
          extent = lowered_->push_back<ConstStmt>(TypedConstant(strides[pos]));
        }
        flat = lowered_->push_back<BinaryOpStmt>(BinaryOpType::mul, flat, extent);
        flat = lowered_->push_back<BinaryOpStmt>(BinaryOpType::add, flat,
                                                lowered_indices[pos]);
      }
      lowered_indices = {flat};
      strides = {1};
    }
    auto *linearized =
        lowered_->push_back<LinearizeStmt>(lowered_indices, strides);

    last = handle_snode_at_level(i, linearized, last);
  }
}

}  // namespace taichi::lang
