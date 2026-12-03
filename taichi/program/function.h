#pragma once

#include <unordered_set>
#include "taichi/program/callable.h"
#include "taichi/program/function_key.h"

namespace taichi::lang {

class Program;
class Stmt;

class Function : public Callable {
 public:
  enum class IRStage : int {
    None = 0,
    AST = 1,
    InitialIR = 2,
    BeforeLowerAccess = 3,
    OptimizedIR = 4
  };

  FunctionKey func_key;

  Function(Program *program, const FunctionKey &func_key);

  // Set the function body to a frontend Python function which generates the C++
  // AST.
  void set_function_body(const std::function<void()> &func);

  // Set the function body to a CHI IR.
  void set_function_body(std::unique_ptr<IRNode> func_body);

  // A kernel-owned, scalar inline template. Lower once, clone at each call
  // before autodiff/offloading; this never creates a device function call.
  // The callback reports whether the ordinary inline return is an lvalue.
  void set_inline_body(const std::function<bool()> &func);

  bool is_inline_template() const {
    return is_inline_template_;
  }

  bool inline_returns_lvalue() const {
    return inline_returns_lvalue_;
  }

  // Automatic JIT/AOT boundaries share lowering work but retain ti.func's final
  // backend inline policy. AOT archives keep the boundary until consumption;
  // explicit real_func definitions retain their own policy.
  void set_backend_inline(bool value) {
    backend_inline_ = value;
  }
  bool backend_inline() const {
    return backend_inline_;
  }

  [[nodiscard]] std::string get_name() const override;

  const std::optional<std::string> &try_get_ast_serialization_data() const {
    return ast_serialization_data_;
  }

  void set_ir_stage(IRStage type) {
    ir_stage_ = type;
  }

  IRStage ir_stage() const {
    return ir_stage_;
  }

  // Preserve this specialization's captured definition before destructive
  // device lowering. Shared callers keep using the existing device IR cache;
  // unified export reads the pre-device body without recapturing Python state.
  void preserve_source_ir();

  IRNode *source_ir() const {
    return source_ir_ ? source_ir_.get() : ir.get();
  }

  IRStage source_ir_stage() const {
    return source_ir_ ? source_ir_stage_ : ir_stage_;
  }

  std::unordered_set<Stmt *> store_dests;

  const std::vector<int> &source_snode_tree_dependencies() const {
    return source_snode_tree_dependencies_;
  }

  bool definition_retired() const {
    return ir == nullptr && ir_stage_ != IRStage::None;
  }

  void retire_definition();

 private:
  bool is_inline_template_{false};
  bool inline_returns_lvalue_{false};
  bool backend_inline_{false};
  IRStage ir_stage_{IRStage::None};
  std::unique_ptr<IRNode> source_ir_;
  IRStage source_ir_stage_{IRStage::None};
  std::optional<std::string> ast_serialization_data_;  // For generating AST-Key
  std::vector<int> source_snode_tree_dependencies_;
};

}  // namespace taichi::lang
