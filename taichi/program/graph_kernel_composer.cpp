#include "taichi/program/graph_kernel_composer.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <utility>

#include "picosha2.h"

#include "taichi/ir/analysis.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/visitors.h"
#include "taichi/program/compile_config.h"
#include "taichi/program/graph_builder.h"
#include "taichi/program/kernel.h"
#include "taichi/program/program.h"

namespace taichi::lang {
namespace {

bool qualified_metadata(const GraphKernelMetadata &metadata) {
  if (!metadata.available || metadata.opaque || !metadata.elementwise ||
      metadata.synchronization || !metadata.side_effects.empty()) {
    return false;
  }
  for (const auto &effect : metadata.effects) {
    if (effect.access == "atomic" || effect.access == "opaque" ||
        effect.resource_kind == "opaque") {
      return false;
    }
  }
  return true;
}

std::optional<std::string> canonical_domain(
    const GraphKernelMetadata &metadata,
    const std::vector<aot::Arg> &args) {
  const auto &domain = metadata.iteration_domain;
  if (domain.kind == "constant_range") {
    return fmt::format("constant:{}:{}", domain.begin, domain.end);
  }
  if (domain.kind != "external_tensor" &&
      domain.kind != "scalar_argument") {
    return std::nullopt;
  }
  if (domain.arg_id.size() != 1 || domain.arg_id[0] < 0 ||
      domain.arg_id[0] >= static_cast<int>(args.size())) {
    return std::nullopt;
  }
  return fmt::format("{}:{}:{}", domain.kind, args[domain.arg_id[0]].name,
                     domain.axis);
}

bool flat_source(const GraphMapSource &source) {
  if (source.kernel == nullptr || source.symbolic_args == nullptr ||
      source.metadata == nullptr || source.kernel->definition_retired() ||
      source.kernel->autodiff_mode != AutodiffMode::kNone ||
      !source.kernel->rets.empty()) {
    return false;
  }
  const auto &args = *source.symbolic_args;
  if (args.size() != source.kernel->parameter_list.size()) {
    return false;
  }
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index].tag != aot::ArgKind::kScalar &&
        args[index].tag != aot::ArgKind::kNdarray) {
      return false;
    }
    const auto parameter = source.kernel->nested_parameters.find(
        std::vector<int>{static_cast<int>(index)});
    if (parameter == source.kernel->nested_parameters.end() ||
        parameter->second.is_argpack) {
      return false;
    }
  }
  return source.kernel->nested_parameters.size() == args.size();
}

bool qualified_source(const GraphMapSource &source) {
  return flat_source(source) && qualified_metadata(*source.metadata);
}

bool build_argument_union(
    const std::vector<GraphMapSource> &sources,
    std::vector<aot::Arg> *combined_args,
    std::vector<Callable::Parameter> *combined_parameters,
    std::vector<std::vector<int>> *remaps) {
  std::unordered_map<std::string, int> indices;
  auto append = [&](const GraphMapSource &source,
                    std::vector<int> *remap) {
    const auto &args = *source.symbolic_args;
    remap->reserve(args.size());
    for (std::size_t index = 0; index < args.size(); ++index) {
      const auto &arg = args[index];
      const auto &parameter = source.kernel->parameter_list[index];
      const auto found = indices.find(arg.name);
      if (found != indices.end()) {
        const int combined_index = found->second;
        if ((*combined_args)[combined_index] != arg ||
            !((*combined_parameters)[combined_index] == parameter)) {
          return false;
        }
        remap->push_back(combined_index);
        continue;
      }
      const int combined_index = static_cast<int>(combined_args->size());
      indices.emplace(arg.name, combined_index);
      combined_args->push_back(arg);
      combined_parameters->push_back(parameter);
      remap->push_back(combined_index);
    }
    return true;
  };
  remaps->reserve(sources.size());
  for (const auto &source : sources) {
    remaps->emplace_back();
    if (!append(source, &remaps->back())) {
      return false;
    }
  }
  return true;
}

class FlatArgumentRemapper final : public BasicStmtVisitor {
 public:
  explicit FlatArgumentRemapper(const std::vector<int> &remap)
      : remap_(remap) {
    allow_undefined_visitor = true;
  }

  using BasicStmtVisitor::visit;

  void visit(ArgLoadStmt *stmt) override {
    remap_path(&stmt->arg_id);
  }

  void visit(ExternalTensorShapeAlongAxisStmt *stmt) override {
    remap_path(&stmt->arg_id);
  }

  void visit(ExternalTensorBasePtrStmt *stmt) override {
    remap_path(&stmt->arg_id);
  }

  bool valid() const {
    return valid_;
  }

 private:
  void remap_path(std::vector<int> *path) {
    if (path->size() != 1 || (*path)[0] < 0 ||
        (*path)[0] >= static_cast<int>(remap_.size())) {
      valid_ = false;
      return;
    }
    (*path)[0] = remap_[(*path)[0]];
  }

  const std::vector<int> &remap_;
  bool valid_{true};
};

std::unique_ptr<IRNode> lower_to_preoffload(const CompileConfig &config,
                                            Kernel *kernel,
                                            const std::vector<int> &remap) {
  auto ir = irpass::analysis::clone(kernel->ir.get());
  irpass::compile_to_offloads(ir.get(), config, kernel,
                              /*verbose=*/false,
                              /*autodiff_mode=*/AutodiffMode::kNone,
                              /*ad_use_stack=*/true,
                              /*start_from_ast=*/kernel->ir_is_ast(),
                              /*graph_metadata=*/nullptr,
                              /*stop_before_offload=*/true);
  FlatArgumentRemapper remapper(remap);
  ir->accept(&remapper);
  return remapper.valid() ? std::move(ir) : nullptr;
}

struct SingleLoopIR {
  VecStatement setup;
  std::unique_ptr<RangeForStmt> loop;
};

std::optional<SingleLoopIR> split_single_loop(std::unique_ptr<IRNode> ir) {
  auto *block = ir ? ir->cast<Block>() : nullptr;
  if (block == nullptr || block->statements.empty() ||
      !block->statements.back()->is<RangeForStmt>()) {
    return std::nullopt;
  }
  for (std::size_t index = 0; index + 1 < block->statements.size(); ++index) {
    if (block->statements[index]->is_container_statement() ||
        block->statements[index]->has_global_side_effect()) {
      return std::nullopt;
    }
  }
  SingleLoopIR result;
  while (block->statements.size() > 1) {
    result.setup.push_back(block->extract(0));
  }
  auto loop = block->extract(0);
  result.loop.reset(loop.release()->as<RangeForStmt>());
  return result;
}

bool compatible_loops(const RangeForStmt &first, const RangeForStmt &second) {
  return !first.reversed && !second.reversed &&
         first.is_bit_vectorized == second.is_bit_vectorized &&
         first.num_cpu_threads == second.num_cpu_threads &&
         first.block_dim == second.block_dim &&
         first.strictly_serialized == second.strictly_serialized;
}

class LoopIndexRebaser final : public BasicStmtVisitor {
 public:
  LoopIndexRebaser(RangeForStmt *source, RangeForStmt *destination)
      : source_(source), destination_(destination) {
    allow_undefined_visitor = true;
  }

  using BasicStmtVisitor::visit;

  void visit(LoopIndexStmt *stmt) override {
    if (stmt->loop == source_) {
      stmt->loop = destination_;
    }
  }

 private:
  RangeForStmt *source_{nullptr};
  RangeForStmt *destination_{nullptr};
};

std::unique_ptr<IRNode> fuse_preoffload_loops(
    std::vector<SingleLoopIR> loops) {
  if (loops.size() < 2 || loops.size() > 4) {
    return nullptr;
  }
  for (std::size_t index = 1; index < loops.size(); ++index) {
    if (!compatible_loops(*loops[0].loop, *loops[index].loop)) {
      return nullptr;
    }
  }
  for (std::size_t index = 1; index < loops.size(); ++index) {
    LoopIndexRebaser rebaser(loops[index].loop.get(), loops[0].loop.get());
    loops[index].loop->body->accept(&rebaser);
    while (!loops[index].loop->body->statements.empty()) {
      loops[0].loop->body->insert(loops[index].loop->body->extract(0));
    }
  }

  auto root = std::make_unique<Block>();
  for (auto &loop : loops) {
    root->insert(std::move(loop.setup));
  }
  root->insert(std::move(loops[0].loop));
  return root;
}

}  // namespace

std::optional<GraphMapComposition> compose_graph_map_kernels(
    const CompileConfig &config,
    const std::vector<GraphMapSource> &sources) {
  if (sources.size() < 2 || sources.size() > 4 || config.debug) {
    return std::nullopt;
  }
  const auto &first = sources.front();
  if (!qualified_source(first)) {
    return std::nullopt;
  }
  const auto first_domain =
      canonical_domain(*first.metadata, *first.symbolic_args);
  if (!first_domain) {
    return std::nullopt;
  }
  for (std::size_t index = 1; index < sources.size(); ++index) {
    const auto &source = sources[index];
    if (!qualified_source(source) ||
        first.kernel->program != source.kernel->program ||
        canonical_domain(*source.metadata, *source.symbolic_args) !=
            first_domain) {
      return std::nullopt;
    }
  }

  GraphMapComposition result;
  std::vector<Callable::Parameter> parameters;
  std::vector<std::vector<int>> remaps;
  if (!build_argument_union(sources, &result.symbolic_args, &parameters,
                            &remaps)) {
    return std::nullopt;
  }

  // A lowered kernel has no AST cache hash. Its name therefore participates
  // in its compilation identity. Include every compiled source and argument
  // remap, not the first source's process-local name and the source count.
  // This both survives reallocation and distinguishes different consumers
  // or alias patterns following the same producer.
  std::string identity = "graph-map-composition-v1";
  for (std::size_t index = 0; index < sources.size(); ++index) {
    const auto &key = sources[index].kernel->get_cached_kernel_key();
    if (key.empty()) {
      return std::nullopt;
    }
    identity += fmt::format("|{}:{}|{}:", key.size(), key, remaps[index].size());
    for (const auto argument : remaps[index]) {
      identity += fmt::format("{},", argument);
    }
  }
  const auto fused_name =
      "graph_fused_map_" + picosha2::hash256_hex_string(identity);

  std::vector<SingleLoopIR> loops;
  loops.reserve(sources.size());
  for (std::size_t index = 0; index < sources.size(); ++index) {
    auto ir = lower_to_preoffload(config, sources[index].kernel, remaps[index]);
    auto loop = split_single_loop(std::move(ir));
    if (!loop) {
      return std::nullopt;
    }
    loops.push_back(std::move(*loop));
  }
  auto fused_ir = fuse_preoffload_loops(std::move(loops));
  if (!fused_ir) {
    return std::nullopt;
  }

  result.kernel = std::make_unique<Kernel>(
      *first.kernel->program, std::move(fused_ir), fused_name);
  result.kernel->parameter_list = std::move(parameters);
  for (std::size_t index = 0; index < result.kernel->parameter_list.size();
       ++index) {
    result.kernel->nested_parameters[{static_cast<int>(index)}] =
        result.kernel->parameter_list[index];
  }
  result.kernel->finalize_params();
  return result;
}

namespace {

// Prove that a lane outside a device-published prefix does nothing.
// Follow only the path where index < count is false. The frontend may
// implement short circuiting with private boolean temporaries. Any other
// operation on this path (even a second array read) rejects the shortcut.
class InactiveLane {
 public:
  GlobalLoadStmt *prove(RangeForStmt *range,
                        const GraphKernelMetadata &metadata,
                        const std::vector<int> &remap) {
    if (!visit(range->body.get(), range) || !compared_)
      return nullptr;
    // All aliases of the same symbol in this dispatch must be read-only.
    // The standalone binding check separates distinct symbols. A later
    // serial dispatch is free to publish a different count for the next turn.
    bool read = false;
    for (const auto &effect : metadata.effects) {
      if (remap[effect.arg_id[0]] == count_->arg_id[0]) {
        if (effect.access != "read")
          return nullptr;
        read = true;
      }
    }
    return read ? value_ : nullptr;
  }

 private:
  bool visit(Block *block, RangeForStmt *range) {
    for (const auto &statement : block->statements) {
      auto *s = statement.get();
      if (s->is<LoopIndexStmt>() || s->is<ArgLoadStmt>() ||
          s->is<ExternalPtrStmt>() || s->is<AllocaStmt>())
        continue;
      if (auto *c = s->cast<ConstStmt>()) {
        if (c->ret_type == PrimitiveType::u1)
          known_[c] = c->val.val_uint1();
      } else if (auto *store = s->cast<LocalStoreStmt>()) {
        if (!store->dest->is<AllocaStmt>() || !known_.count(store->val))
          return false;
        known_[store->dest] = known_.at(store->val);
      } else if (auto *load = s->cast<LocalLoadStmt>()) {
        if (load->ret_type != PrimitiveType::u1 || !known_.count(load->src))
          return false;
        known_[load] = known_.at(load->src);
      } else if (auto *load = s->cast<GlobalLoadStmt>()) {
        auto *p = load->src->cast<ExternalPtrStmt>();
        if (value_ || load->ret_type != PrimitiveType::i32 || !p || p->ndim ||
            p->byte_offset || p->is_grad || !p->indices.empty() ||
            !p->element_shape.empty())
          return false;
        count_ = p->base_ptr->cast<ArgLoadStmt>();
        if (!count_ || count_->arg_id.size() != 1)
          return false;
        value_ = load;
      } else if (auto *cmp = s->cast<BinaryOpStmt>()) {
        auto *i = cmp->lhs->cast<LoopIndexStmt>();
        if (!i || i->loop != range || i->index != 0 ||
            cmp->op_type != BinaryOpType::cmp_lt || cmp->rhs != value_)
          return false;
        known_[cmp] = false;
        compared_ = true;
      } else if (auto *branch = s->cast<IfStmt>()) {
        if (!known_.count(branch->cond))
          return false;
        auto &path = known_.at(branch->cond) ? branch->true_statements
                                             : branch->false_statements;
        if (path && !visit(path.get(), range))
          return false;
      } else {
        return false;
      }
    }
    return true;
  }

  std::unordered_map<Stmt *, bool> known_;
  ArgLoadStmt *count_{nullptr};
  GlobalLoadStmt *value_{nullptr};
  bool compared_{false};
};

// Give each lane its own increasing subsequence of the original parallel
// domain. No rendezvous inside a tile: only the complete enclosing block
// participates in the barriers between stages.
void append_prefix(Block *body,
                   RangeForStmt *range,
                   GlobalLoadStmt *count,
                   Stmt *lane,
                   Stmt *zero,
                   Stmt *width) {
  auto *arg = body->insert(count->src->as<ExternalPtrStmt>()->base_ptr->clone());
  auto *ptr = body->push_back<ExternalPtrStmt>(
      arg, std::vector<Stmt *>{}, 0, std::vector<int>{});
  auto *live = body->push_back<GlobalLoadStmt>(ptr);
  auto *n = body->push_back<BinaryOpStmt>(BinaryOpType::min, live, range->end);
  auto *end = body->push_back<BinaryOpStmt>(BinaryOpType::max, n, zero);
  auto *one = body->push_back<ConstStmt>(TypedConstant(int32_t(1)));
  auto *pad = body->push_back<BinaryOpStmt>(BinaryOpType::sub, width, one);
  auto *rounded = body->push_back<BinaryOpStmt>(BinaryOpType::add, end, pad);
  auto *tiles = body->push_back<BinaryOpStmt>(BinaryOpType::div, rounded, width);
  auto *loop = body->push_back<RangeForStmt>(
      zero, tiles, std::make_unique<Block>(), false, 1, 0, true)
                   ->as<RangeForStmt>();
  auto *tile = loop->body.get();
  auto *j = tile->push_back<LoopIndexStmt>(loop, 0);
  auto *offset = tile->push_back<BinaryOpStmt>(BinaryOpType::mul, j, width);
  auto *index = tile->push_back<BinaryOpStmt>(BinaryOpType::add, offset, lane);
  auto *valid = tile->push_back<BinaryOpStmt>(BinaryOpType::cmp_lt, index, end);
  irpass::replace_all_usages_with(range->body.get(), count, live);
  auto indices = irpass::analysis::gather_statements(
      range->body.get(), [range](Stmt *s) {
        auto *i = s->cast<LoopIndexStmt>();
        return i && i->loop == range;
      });
  for (auto *i : indices) {
    irpass::replace_all_usages_with(range->body.get(), i, index);
    i->parent->erase(i);
  }
  tile->push_back<IfStmt>(valid)->as<IfStmt>()->set_true_statements(
      std::move(range->body));
}

// No source operation may depend on lane layout or bypass a barrier.
std::unique_ptr<Block> compose_block_while(std::unique_ptr<Block> source,
                                           int predicate,
                                           DataType descriptor,
                                           int budget,
                                           RangeForStmt *first_scan,
                                           const GraphKernelMetadata &first,
                                           const std::vector<int> &remap) {
  if (budget < 1 || budget > 16 ||
      irpass::analysis::any_statement(source.get(), [](Stmt *s) {
        return s->is<ContinueStmt>() || s->is<WhileControlStmt>() ||
               s->is<InternalFuncStmt>() || s->is<LoopLinearIndexStmt>() ||
               s->is<GlobalThreadIndexStmt>() || s->is<BlockCornerIndexStmt>() ||
               s->is<LoopUniqueStmt>() || s->is<RangeAssumptionStmt>() ||
               (s->is<AllocaStmt>() && s->as<AllocaStmt>()->is_shared) ||
               (s->is<AtomicOpStmt>() &&
                !s->as<AtomicOpStmt>()->dest->is<AllocaStmt>() &&
                s->ret_type != PrimitiveType::i32);
      }))
    return nullptr;
  int width = 0;
  RangeForStmt *last = nullptr;
  GlobalLoadStmt *prefix = nullptr;
  for (const auto &stmt : source->statements) {
    auto *range = stmt->cast<RangeForStmt>();
    if (!range)
      continue;
    auto *lo = range->begin->cast<ConstStmt>();
    auto *hi = range->end->cast<ConstStmt>();
    if (!lo || !hi || lo->ret_type != PrimitiveType::i32 ||
        hi->ret_type != PrimitiveType::i32 || lo->val.val_int32() != 0 ||
        range->block_dim || range->model_block_dim || range->reversed ||
        range->is_bit_vectorized || range->strictly_serialized ||
        !range->device_options.empty() || range->one_to_one ||
        !range->range_hint.empty() ||
        irpass::analysis::any_statement(range->body.get(), [](Stmt *s) {
          return s->is<RangeForStmt>();
        }))
      return nullptr;
    const auto n = hi->val.val_int32();
    if (n > 256) {
      // Cap the serial work per lane. Only a single prefix scan can
      // use the first dispatch's read-only proof.
      if (range != first_scan || last || n > 16384)
        return nullptr;
      prefix = InactiveLane().prove(range, first, remap);
      if (!prefix)
        return nullptr;
      width = n > 4096 ? 512 : 256;
    } else {
      if (prefix || (n != 32 && n != 64 && n != 128 && n != 256) ||
          (width && n != width))
        return nullptr;
      width = n;
    }
    last = range;
  }
  if (!last)
    return nullptr;

  auto root = std::make_unique<Block>();
  auto *zero = root->push_back<ConstStmt>(TypedConstant(int32_t(0)));
  auto *end = root->push_back<ConstStmt>(TypedConstant(int32_t(width)));
  auto *outer = root->push_back<RangeForStmt>(
      zero, end, std::make_unique<Block>(), false, 1, width, false)
                    ->as<RangeForStmt>();
  auto *lanes = outer->body.get();
  auto *lane = lanes->push_back<LoopIndexStmt>(outer, 0);
  auto *leader = lanes->push_back<BinaryOpStmt>(BinaryOpType::cmp_eq, lane, zero);
  auto *count = lanes->push_back<AllocaStmt>(PrimitiveType::i32);
  lanes->push_back<LocalStoreStmt>(count, zero);
  auto *limit = lanes->push_back<ConstStmt>(TypedConstant(int32_t(budget)));
  auto body = std::make_unique<Block>();
  auto *step = body->push_back<LocalLoadStmt>(count);
  auto *within = body->push_back<BinaryOpStmt>(BinaryOpType::cmp_lt, step, limit);
  body->push_back<WhileControlStmt>(nullptr, within);
  descriptor.set_is_pointer(true);
  auto *base = body->push_back<ArgLoadStmt>(
      std::vector<int>{predicate}, descriptor, true, false, 0);
  auto *ptr = body->push_back<ExternalPtrStmt>(
      base, std::vector<Stmt *>{}, 0, std::vector<int>{});
  auto *value = body->push_back<GlobalLoadStmt>(ptr);
  // The previous turn ends at a barrier. A collective yields one uniform
  // exit decision, including when the predicate is a negative i32.
  auto *vote = body->push_back<InternalFuncStmt>(
      "block_barrier_and_i32", std::vector<Stmt *>{value}, nullptr, false);
  auto *active = body->push_back<BinaryOpStmt>(BinaryOpType::cmp_ne, vote, zero);
  body->push_back<WhileControlStmt>(nullptr, active);

  auto sync = [&] {
    body->push_back<InternalFuncStmt>("block_barrier", std::vector<Stmt *>{},
                                     nullptr, false);
  };
  auto serial = [&](std::unique_ptr<Block> block) {
    body->push_back<IfStmt>(leader)->as<IfStmt>()->set_true_statements(
        std::move(block));
    sync();
  };
  while (source->size()) {
    auto stmt = source->extract(0);
    if (auto *range = stmt->cast<RangeForStmt>()) {
      if (prefix) {
        append_prefix(body.get(), range, prefix, lane, zero, end);
      } else {
        LoopIndexRebaser rebase(range, outer);
        range->body->accept(&rebase);
        while (range->body->size())
          body->insert(range->body->extract(0));
      }
      sync();
      if (range == last)
        break;
    } else if (stmt->is<GlobalStoreStmt>()) {
      auto store = std::make_unique<Block>();
      store->insert(std::move(stmt));
      serial(std::move(store));
    } else if (stmt->is<ConstStmt>() || stmt->is<ArgLoadStmt>() ||
               stmt->is<ExternalPtrStmt>()) {
      body->insert(std::move(stmt));
    } else {
      return nullptr;
    }
  }
  // Keep the entire ordered update and terminal check on lane zero,
  // including actions after the predicate becomes false.
  serial(std::move(source));
  auto *one = body->push_back<ConstStmt>(TypedConstant(int32_t(1)));
  auto *next = body->push_back<BinaryOpStmt>(BinaryOpType::add, step, one);
  body->push_back<LocalStoreStmt>(count, next);
  lanes->push_back<WhileStmt>(std::move(body));
  return root;
}

// The predicate is absent from every source except the final serial
// condition. Each parallel iteration and serial region may therefore
// read it directly, including for arbitrary negative true values.
void append_guard(Block *target,
                  std::unique_ptr<Block> body,
                  int index,
                  DataType descriptor) {
  descriptor.set_is_pointer(true);
  auto *base = target->push_back<ArgLoadStmt>(
      std::vector<int>{index}, descriptor, true, false, 0);
  auto *ptr = target->push_back<ExternalPtrStmt>(
      base, std::vector<Stmt *>{}, 0, std::vector<int>{});
  auto *value = target->push_back<GlobalLoadStmt>(ptr);
  auto *zero = target->push_back<ConstStmt>(TypedConstant(int32_t(0)));
  auto *active = target->push_back<BinaryOpStmt>(BinaryOpType::cmp_ne,
                                                value, zero);
  target->push_back<IfStmt>(active)->as<IfStmt>()->set_true_statements(
      std::move(body));
}

bool append_guarded_source(Block *root,
                           Block *source,
                           int index,
                           DataType descriptor) {
  // Keep constant ranges parallel. Only pure address setup may escape
  // the guards. In particular, never evaluate an inactive dynamic bound.
  RangeForStmt *loop = nullptr;
  for (const auto &stmt : source->statements) {
    if (auto *range = stmt->cast<RangeForStmt>()) {
      if (loop)
        return false;
      loop = range;
    }
  }
  if (loop) {
    if (!loop->begin->is<ConstStmt>() || !loop->end->is<ConstStmt>() ||
        loop->strictly_serialized || loop->one_to_one || loop->model_block_dim ||
        !loop->device_options.empty())
      return false;
    while (source->statements.front().get() != loop) {
      auto stmt = source->extract(0);
      if (stmt->is<GlobalStoreStmt>()) {
        auto store = std::make_unique<Block>();
        store->insert(std::move(stmt));
        append_guard(root, std::move(store), index, descriptor);
      } else if (stmt->is<ConstStmt>() || stmt->is<ArgLoadStmt>() ||
                 stmt->is<ExternalPtrStmt>()) {
        root->insert(std::move(stmt));
      } else {
        return false;
      }
    }
    auto guarded = std::make_unique<Block>();
    append_guard(guarded.get(), std::move(loop->body), index, descriptor);
    guarded->set_parent_stmt(loop);
    loop->body = std::move(guarded);
    root->insert(source->extract(0));
  }
  if (source->size()) {
    auto serial = std::make_unique<Block>();
    while (source->size())
      serial->insert(source->extract(0));
    append_guard(root, std::move(serial), index, descriptor);
  }
  return true;
}

}  // namespace

std::unique_ptr<aot::CompiledGraph> compose_cuda_while_tail(
    Program &program,
    const aot::CompiledGraph &chunk,
    const std::string &direct_predicate,
    int block_budget) {
  const auto &config = program.compile_config();
  const auto size = chunk.dispatches.size();
  if (config.arch != Arch::cuda || config.debug || config.kernel_profiler ||
      config.check_out_of_bound || size < 2 ||
      chunk.has_parallel_dispatch_groups() ||
      chunk.has_indirect_dispatches()) {
    return nullptr;
  }
  std::vector<GraphMapSource> sources;
  const bool direct = !direct_predicate.empty();
  if (block_budget && !direct)
    return nullptr;
  int predicate = -1;
  for (auto i = direct ? 0 : size - 2; i < size; ++i) {
    const auto &d = chunk.dispatches[i];
    if (!d.jit_belongs_to_program(program))
      return nullptr;
    GraphMapSource source{d.ti_kernel, &d.symbolic_args, d.graph_metadata.get()};
    if (!flat_source(source) || !source.kernel->ir ||
        !source.kernel->ir_is_ast() || !d.dispatch_label.empty() ||
        source.kernel->get_compile_tier_override() ||
        source.kernel->get_task_launch_policy() ||
        source.kernel->get_kernel_optimization_spec() ||
        source.kernel->get_offload_execution_plan() ||
        !d.argument_bindings.empty() || d.source_dispatches.size() != 1 ||
        d.cuda_bounded_dispatch || d.cuda_capture_command ||
        !d.snode_tree_dependencies.empty() || source.kernel->program != &program) {
      return nullptr;
    }
    const auto &metadata = *source.metadata;
    if (!metadata.available || metadata.opaque ||
        metadata.version != GraphKernelMetadata::kVersion) {
      return nullptr;
    }
    for (const auto &effect : metadata.side_effects) {
      if (effect != "atomic")
        return nullptr;
    }
    for (const auto &effect : metadata.effects) {
      if (effect.resource_kind != "argument" || effect.is_grad ||
          effect.arg_id.size() != 1 || effect.arg_id[0] < 0 ||
          std::size_t(effect.arg_id[0]) >= d.symbolic_args.size() ||
          (effect.access != "read" && effect.access != "write" &&
           effect.access != "read_write" && effect.access != "atomic"))
        return nullptr;
    }
    for (std::size_t j = 0; j < d.symbolic_args.size(); ++j) {
      const auto &arg = d.symbolic_args[j];
      if (direct && arg.name == direct_predicate) {
        if (i != size - 1 || predicate >= 0)
          return nullptr;
        predicate = static_cast<int>(j);
      }
      // Only ordinary buffers and a scalar integer condition. Do not
      // combine floating-point termination tests across a store boundary.
      if (arg.tag != aot::ArgKind::kNdarray || arg.struct_dtype ||
          arg.needs_grad.value_or(false) || !arg.element_shape.empty() ||
          (i == size - 1 &&
           (arg.field_dim != 0 || arg.dtype_id != PrimitiveTypeID::i32)))
        return nullptr;
    }
    sources.push_back(source);
  }

  std::vector<aot::Arg> args;
  std::vector<Callable::Parameter> parameters;
  std::vector<std::vector<int>> remaps;
  if (!build_argument_union(sources, &args, &parameters, &remaps) ||
      args.size() > taichi_max_num_args_extra)
    return nullptr;
  std::string identity = "cuda-ordered-tail-v1";
  if (direct) {
    if (predicate < 0)
      return nullptr;
    predicate = remaps.back()[predicate];
    identity = fmt::format("cuda-guarded-iteration-v1:{}", predicate);
  }
  auto root = std::make_unique<Block>();
  RangeForStmt *first_scan = nullptr;
  for (std::size_t i = 0; i < sources.size(); ++i) {
    auto *kernel = sources[i].kernel;
    const auto key = kernel->get_cached_kernel_key();
    if (key.empty())
      return nullptr;
    identity += fmt::format("|{}:{}|{}:", key.size(), key, remaps[i].size());
    for (auto argument : remaps[i])
      identity += fmt::format("{},", argument);
    auto ir = lower_to_preoffload(config, kernel, remaps[i]);
    auto *block = ir ? ir->cast<Block>() : nullptr;
    // Concatenate whole statements. Never move the check into a parallel
    // range, past an early return or across an opaque operation.
    const bool last = i + 1 == sources.size();
    if (!block || block->statements.empty() ||
        irpass::analysis::any_statement(block, [last](Stmt *stmt) {
          return stmt->is<ReturnStmt>() || stmt->is<PrintStmt>() ||
                 stmt->is<RandStmt>() || stmt->is<GlobalPtrStmt>() ||
                 stmt->is<AssertStmt>() || stmt->is<FuncCallStmt>() ||
                 stmt->is<ExternalFuncCallStmt>() || stmt->is<WhileStmt>() ||
                 stmt->is<StructForStmt>() || stmt->is<OffloadedStmt>() ||
                 (last && stmt->is<RangeForStmt>());
        })) {
      return nullptr;
    }
    if (block_budget && i == 0 && sources.size() == 3)
      first_scan = block->statements.back()->cast<RangeForStmt>();
    if (direct && !block_budget) {
      if (!append_guarded_source(root.get(), block, predicate,
                                 parameters[predicate].get_dtype()))
        return nullptr;
    } else {
      while (!block->statements.empty())
        root->insert(block->extract(0));
    }
  }
  if (block_budget) {
    root = compose_block_while(std::move(root), predicate,
                               parameters[predicate].get_dtype(), block_budget,
                               first_scan, *sources.front().metadata, remaps.front());
    if (!root)
      return nullptr;
    identity += fmt::format("|block-while-v1:{}", block_budget);
  }
  auto kernel = std::make_shared<Kernel>(
      program, std::move(root),
      "graph_ordered_tail_" + picosha2::hash256_hex_string(identity));
  kernel->parameter_list = std::move(parameters);
  for (std::size_t i = 0; i < args.size(); ++i)
    kernel->nested_parameters[{static_cast<int>(i)}] = kernel->parameter_list[i];
  kernel->finalize_params();
  irpass::type_check(kernel->ir.get(), config);
  irpass::analysis::verify(kernel->ir.get());
  auto compiled = Dispatch(kernel.get(), args).compile_dispatch();
  auto expected = chunk.dispatches[size - 2].compiled_task_count;
  if (direct) {
    for (std::size_t i = 0; i + 2 < size; ++i)
      expected += chunk.dispatches[i].compiled_task_count;
  }
  // Only our inserted collectives can be opaque here. Preserve that
  // classification on the private entry; it cannot be reordered or
  // composed again. All original sources passed the full effect check.
  if (block_budget)
    expected = 1;
  if (compiled.compiled_task_count != expected ||
      chunk.dispatches.back().compiled_task_count != 1 ||
      !compiled.graph_metadata || !compiled.graph_metadata->available ||
      (!block_budget && compiled.graph_metadata->opaque))
    return nullptr;
  std::unordered_map<std::string, aot::Arg> bindings;
  for (const auto &arg : args)
    bindings.emplace(arg.name, arg);
  auto result = std::make_unique<aot::CompiledGraph>(
      std::vector<aot::CompiledDispatch>{std::move(compiled)},
      std::move(bindings));
  result->owned_jit_kernels.push_back(std::move(kernel));
  return result;
}

}  // namespace taichi::lang
