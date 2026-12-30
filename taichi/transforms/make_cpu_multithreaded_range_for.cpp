#include "taichi/codegen/cpu/range_partition.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/ir.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/visitors.h"
#include "taichi/transforms/utils.h"

namespace taichi::lang {

namespace {

using TaskType = OffloadedStmt::TaskType;

/* This pass divides the range-for loop into multithreading blocks, and
 * inserts a new range-for loop that iterates over the number of threads
 * available on the CPU. The computing logics in the original range-for
 * loop are then packed into an inner serial for loop. In a nutshell,
 * the outer offloaded range-for loop is used to parallelize the computation,
 * and inner range-for loop conducts real computation logics.
 *
 * For example, the following code:
 *
 *   @ti.kernel
 *   def foo():
 *     for i in range(1024):
 *       a[i] = i
 *
 * becomes:
 *
 *   @ti.kernel
 *   def foo():
 *     for __chunk in range(2):
 *       block_begin = __chunk * 512
 *       block_end = min(block_begin + 512, 1024)
 *       for i in range(block_begin, block_end):
 *           a[i] = i
 *
 * for a CPU configuration with 8 threads. Flat loops use a minimum chunk
 * of 512. Statically empty trailing chunks need not reach the scheduler.
 *
 * This pass is only applied to range-for loops that are offloaded to
 * CPUs. The number of threads is determined by the config option
 * "cpu_max_num_threads".
 *
 * The effect is that more invarants in the inner most can be identified and
 * moved outside, so that LLVM has more chance to vectorize the innermost
 * loop. This pass especially accelerates simple single level loops, e.g.
 * memcpy and vecadd, even when the loop bounds are determined at runtime.
 */

struct CpuChunks {
  int count;
  int min_size;
};

CpuChunks partition(const OffloadedStmt *task, const CompileConfig &config) {
  const int num_threads = config.cpu_max_num_threads;
  if (!task->const_begin || !task->const_end || num_threads <= 0) {
    return {num_threads, kCpuMinChunkSize};
  }
  // An empty body iteration does not imply an empty auxiliary block. Preserve
  // independently supplied xlogues (normal TLS lowering happens after us).
  for (const auto *block : {task->tls_prologue.get(), task->tls_epilogue.get(),
                            task->bls_prologue.get(), task->bls_epilogue.get()}) {
    if (block && block->size() != 0) {
      return {num_threads, kCpuMinChunkSize};
    }
  }
  const auto count = [&](int grain) {
    return cpu_range_chunk_count(task->begin_value, task->end_value,
                                 num_threads, grain);
  };
  const CpuChunks flat{count(kCpuMinChunkSize), kCpuMinChunkSize};
  if (flat.count <= 0 || flat.count >= num_threads ||
      task->num_cpu_threads != num_threads || task->source_block_dim_explicit ||
      config.opt_level <= 0 || config.debug || !task->body)
    return flat;

  // A long inner loop alone can be a cheap, vectorized stencil. Account for
  // its trip count only when its body computes square roots or inverse roots.
  constexpr int64_t min_inner_iterations = 16384;
  int grain = kCpuMinChunkSize;
  for (const auto &stmt : task->body->statements) {
    auto *loop = stmt->cast<RangeForStmt>();
    if (!loop)
      continue;
    auto *lo = loop->begin->cast<ConstStmt>();
    auto *hi = loop->end->cast<ConstStmt>();
    if (!lo || !hi || lo->ret_type != PrimitiveType::i32 ||
        hi->ret_type != PrimitiveType::i32)
      continue;
    const int64_t trip = int64_t(hi->val.val_int32()) - lo->val.val_int32();
    if (trip <= 0)
      continue;
    const int nested_grain = int((min_inner_iterations + trip - 1) / trip);
    if (nested_grain < grain && count(nested_grain) > flat.count &&
        irpass::analysis::any_statement(loop->body.get(), [](Stmt *s) {
          auto *op = s->cast<UnaryOpStmt>();
          return op && (op->op_type == UnaryOpType::sqrt ||
                        op->op_type == UnaryOpType::rsqrt);
        }))
      grain = nested_grain;
  }
  if (grain == kCpuMinChunkSize)
    return flat;
  // Preserve the grouping of shared reductions and worker-sensitive effects.
  if (irpass::analysis::any_statement(task->body.get(), [](Stmt *s) {
        return s->is<AtomicOpStmt>() || s->is<RandStmt>() ||
               s->is<GlobalThreadIndexStmt>() || s->is<PrintStmt>() ||
               s->is<InternalFuncStmt>() || s->is<FuncCallStmt>() ||
               s->is<ExternalFuncCallStmt>();
      }))
    return flat;
  return {count(grain), grain};
}

class MakeCPUMultithreadedRangeFor : public BasicStmtVisitor {
 public:
  explicit MakeCPUMultithreadedRangeFor(const CompileConfig &config)
      : config(config) {
  }

  void visit(Block *block) override {
    for (auto &s_ : block->statements) {
      s_->accept(this);
    }
  }

  void visit(OffloadedStmt *offloaded) override {
    if (offloaded->task_type != TaskType::range_for) {
      return;
    }
    // Device-bounded Graph ranges publish their effective end immediately
    // before the scheduler runs. Keep the original logical range intact so
    // the scheduler can clamp it directly; partitioning a fixed-capacity
    // range into CPU-thread chunks here would make the dynamic end count
    // chunks instead of logical iterations.
    if (offloaded->one_to_one) {
      return;
    }

    const auto chunks = partition(offloaded, config);
    auto offloaded_body = std::make_unique<Block>();
    auto one = offloaded_body->insert(
        Stmt::make_typed<ConstStmt>(TypedConstant(PrimitiveType::i32, 1)));
    auto minimal_block_range =
        offloaded_body->insert(Stmt::make_typed<ConstStmt>(
            TypedConstant(PrimitiveType::i32, chunks.min_size)));
    auto num_threads = offloaded_body->insert(Stmt::make_typed<ConstStmt>(
        TypedConstant(PrimitiveType::i32, config.cpu_max_num_threads)));
    auto thread_index =
        offloaded_body->insert(Stmt::make_typed<LoopIndexStmt>(offloaded, 0));

    // Retrieve range-for bounds.
    Stmt *begin_stmt;
    Stmt *end_stmt;
    if (offloaded->const_begin) {
      begin_stmt = offloaded_body->insert(Stmt::make_typed<ConstStmt>(
          TypedConstant(PrimitiveType::i32, offloaded->begin_value)));
    } else {
      begin_stmt = offloaded_body->insert(Stmt::make<GlobalTemporaryStmt>(
          offloaded->begin_offset, PrimitiveType::i32));
      begin_stmt =
          offloaded_body->insert(Stmt::make<GlobalLoadStmt>(begin_stmt));
    }
    if (offloaded->const_end) {
      end_stmt = offloaded_body->insert(Stmt::make_typed<ConstStmt>(
          TypedConstant(PrimitiveType::i32, offloaded->end_value)));
    } else {
      end_stmt = offloaded_body->insert(Stmt::make<GlobalTemporaryStmt>(
          offloaded->end_offset, PrimitiveType::i32));
      end_stmt = offloaded_body->insert(Stmt::make<GlobalLoadStmt>(end_stmt));
    }

    // Inner serial block range is
    // max(((end - begin) + (num_threads - 1)) / num_threads,
    // minimal_block_range)
    auto total_range = offloaded_body->insert(Stmt::make_typed<BinaryOpStmt>(
        BinaryOpType::sub, end_stmt, begin_stmt));
    auto saturated_total_range =
        offloaded_body->insert(Stmt::make_typed<BinaryOpStmt>(
            BinaryOpType::sub,
            offloaded_body->insert(Stmt::make_typed<BinaryOpStmt>(
                BinaryOpType::add, total_range, num_threads)),
            one));
    auto block_range = offloaded_body->insert(Stmt::make_typed<BinaryOpStmt>(
        BinaryOpType::floordiv, saturated_total_range, num_threads));
    block_range = offloaded_body->insert(Stmt::make_typed<BinaryOpStmt>(
        BinaryOpType::max, block_range, minimal_block_range));

    // Inner loop begins at
    // begin + block_range * thread_id
    auto block_begin = offloaded_body->insert(Stmt::make_typed<BinaryOpStmt>(
        BinaryOpType::mul, block_range, thread_index));
    block_begin = offloaded_body->insert(Stmt::make_typed<BinaryOpStmt>(
        BinaryOpType::add, begin_stmt, block_begin));

    // Inner loop ends at
    // min(block_begin + block_range), end))
    auto block_end = offloaded_body->insert(Stmt::make_typed<BinaryOpStmt>(
        BinaryOpType::add, block_begin, block_range));
    block_end = offloaded_body->insert(
        Stmt::make_typed<BinaryOpStmt>(BinaryOpType::min, end_stmt, block_end));

    // Create the serial inner loop.
    auto inner_loop = offloaded_body->insert(Stmt::make_typed<RangeForStmt>(
        block_begin, block_end, std::move(offloaded->body),
        /*is_bit_vectorized*/ false, /*num_cpu_threads*/ 1, /*block_dim*/ 1,
        /*strictly_serialized*/ true, offloaded->range_hint));

    irpass::replace_all_usages_with(inner_loop, offloaded, inner_loop);

    // Keep the original range for dynamic scheduling. The body retains
    // exactly the same chunk width, ownership and iteration order.
    if ((!offloaded->const_begin || !offloaded->const_end) &&
        !offloaded->begin_stmt && !offloaded->end_stmt && !offloaded->reversed &&
        chunks.count > 0) {
      offloaded->cpu_dynamic_chunks = true;
      if (offloaded->const_begin)
        offloaded->cpu_logical_begin = offloaded->begin_value;
      if (offloaded->const_end)
        offloaded->cpu_logical_end = offloaded->end_value;
    }

    // Submit the productive chunks with the original worker request.
    offloaded->const_begin = true;
    offloaded->const_end = true;
    offloaded->begin_value = 0;
    offloaded->end_value = chunks.count;
    offloaded->body = std::move(offloaded_body);
    offloaded->body->set_parent_stmt(offloaded);
    offloaded->block_dim = 1;
    modified = true;
  }

  static bool run(IRNode *root, const CompileConfig &config) {
    MakeCPUMultithreadedRangeFor pass(config);
    root->accept(&pass);
    return pass.modified;
  }

 private:
  const CompileConfig &config;
  bool modified{false};
};
}  // namespace

namespace irpass {

void make_cpu_multithreaded_range_for(IRNode *root,
                                      const CompileConfig &config) {
  MakeCPUMultithreadedRangeFor::run(root, config);
}

}  // namespace irpass

}  // namespace taichi::lang
