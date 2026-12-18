#include "offline_cache_util.h"
#include "taichi/analysis/gather_snode_tree_dependencies.h"

#include <set>

#include "taichi/ir/expr.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/ir/ir.h"
#include "taichi/ir/mesh.h"
#include "taichi/ir/type.h"
#include "taichi/program/function.h"
#include "taichi/program/program.h"

namespace taichi::lang {

namespace {

enum class ExprOpCode : std::uint8_t {
  NIL,
#define PER_EXPRESSION(x) x,
#include "taichi/inc/expressions.inc.h"
#undef PER_EXPRESSION
  RepeatedMatrixOperand,
  ScalarizedFieldIndex,
  InvocationSeededRandom,
  RuntimePower,
};

enum class StmtOpCode : std::uint8_t {
  NIL,
  EnterBlock,
  ExitBlock,
  StopGrad,
#define PER_STATEMENT(x) x,
#include "taichi/inc/frontend_statements.inc.h"
#undef PER_STATEMENT
  ArgumentInitialization,
};

enum class ForLoopType : std::uint8_t {
  StructForOnSNode,
  StructForOnExternalTensor,
  MeshFor,
  RangeFor
};

enum class ExternalFuncType : std::uint8_t {
  SO,
  ASM,
  BC,
};

enum class MeshRelationAccessType {
  Access,  // mesh_relation_access
  Size,    // mesh_relation_size
};

class ASTSerializer : public IRVisitor, public ExpressionVisitor {
 private:
  using ExpressionVisitor::visit;
  using IRVisitor::visit;

 public:
  explicit ASTSerializer(std::ostream *os, bool collect_source = false)
      : ExpressionVisitor(false), os_(os), collect_source_(collect_source) {
    this->allow_undefined_visitor = false;
  }

  void set_ostream(std::ostream *os) {
    this->os_ = os;
  }

  std::ostream *get_ostream() {
    return this->os_;
  }

  void visit(Expression *expr) override {
    this->ExpressionVisitor::visit(expr);
  }

  void visit(Stmt *stmt) override {
    this->IRVisitor::visit(stmt);
  }

  void visit(ExprGroup &expr_group) override {
    emit(expr_group.exprs);
  }

  void visit(ArgLoadExpression *expr) override {
    emit(ExprOpCode::ArgLoadExpression);
    emit(expr->dt);
    emit(expr->arg_id);
    emit(expr->is_ptr);
    emit(expr->create_load);
    if (portable_leaf_)
      emit(expr->arg_depth);
  }

  void visit(TexturePtrExpression *expr) override {
    emit(ExprOpCode::TexturePtrExpression);
    emit(expr->arg_id);
    emit(expr->num_dims);
    emit(expr->is_storage);
    emit(expr->format);
    emit(expr->lod);
    emit(expr->collection_capacity);
    if (expr->collection_capacity > 0) {
      emit(expr->collection_index);
    }
  }

  void visit(TextureOpExpression *expr) override {
    emit(ExprOpCode::TextureOpExpression);
    emit(expr->op);
    emit(expr->texture_ptr);
    emit(expr->args.exprs);
  }

  void visit(AccelerationStructurePtrExpression *expr) override {
    emit(ExprOpCode::AccelerationStructurePtrExpression);
    emit(expr->arg_id);
    emit(expr->arg_depth);
  }

  void visit(RandExpression *expr) override {
    // A cached SPIR-V shader embeds its RNG prologue. Keep unrelated
    // kernels and target-neutral leaf identities reusable across this change.
    emit(portable_leaf_ ? ExprOpCode::RandExpression
                        : ExprOpCode::InvocationSeededRandom);
    emit(expr->dt);
  }

  void visit(UnaryOpExpression *expr) override {
    emit(ExprOpCode::UnaryOpExpression);
    emit(expr->type);
    // Older GPU cache entries can contain a non-32-bit OpBitCount or a
    // narrowed CUDA result. Keep ordinary 32-bit counters reusable.
    if (expr->type == UnaryOpType::popcnt &&
        expr->ret_type != PrimitiveType::i32 &&
        expr->ret_type != PrimitiveType::u32) {
      emit(std::string("popcnt-width-v2"));
    }
    if (expr->is_cast()) {
      emit(expr->cast_type);
    }
    emit(expr->operand);
  }

  void visit(BinaryOpExpression *expr) override {
    // Leave portable leaves and expressions with literal powers reusable.
    const bool runtime_power = !portable_leaf_ &&
                               expr->type == BinaryOpType::pow &&
                               !expr->rhs.is<ConstExpression>();
    emit(runtime_power ? ExprOpCode::RuntimePower
                       : ExprOpCode::BinaryOpExpression);
    emit(expr->type);
    emit(expr->lhs);
    emit(expr->rhs);
  }

  void visit(TernaryOpExpression *expr) override {
    emit(ExprOpCode::TernaryOpExpression);
    emit(expr->type);
    emit(expr->op1);
    emit(expr->op2);
    emit(expr->op3);
  }

  void visit(InternalFuncCallExpression *expr) override {
    emit(ExprOpCode::InternalFuncCallExpression);
    emit(expr->op->name);
    emit(expr->args);
  }

  void visit(ExternalTensorExpression *expr) override {
    emit(ExprOpCode::ExternalTensorExpression);
    emit(expr->dt);
    emit(expr->ndim);
    emit(expr->arg_id);
    emit(expr->needs_grad);
    // Equal element types and ranks do not imply equal addressing. These
    // facts survive frontend specialization and change generated pointer code.
    emit(expr->is_grad);
    emit(expr->arg_depth);
    emit(static_cast<int>(expr->boundary));
    emit(expr->byte_offset);
    emit(expr->byte_stride);
    emit(expr->runtime_affine);
  }

  void visit(FieldExpression *expr) override {
    // A live primal may still name a retired adjoint/dual in its metadata.
    // Actual indexing or AD lowering validates that retired expression.
    TI_ERROR_IF(
        expr->snode_retired && expr->snode_grad_type == SNodeGradType::kPrimal,
        "Field's SNodeTree has been destroyed; rebuild the Field/kernel.");
    emit(ExprOpCode::FieldExpression);
    emit(expr->ident);
    emit(expr->dt);
    emit(expr->snode);
    emit(expr->has_ambient);
    emit(expr->ambient_value);
    emit(expr->snode_grad_type);
    emit(expr->adjoint);
    emit(expr->dual);
    emit(expr->adjoint_checkbit);
  }

  void visit(MatrixFieldExpression *expr) override {
    emit(ExprOpCode::MatrixFieldExpression);
    emit(expr->fields);
    emit(expr->element_shape);
    emit(expr->dynamic_index_stride);
  }

  void visit(IndexExpression *expr) override {
    emit(expr->scalarized_field_coordinates ? ExprOpCode::ScalarizedFieldIndex
                                            : ExprOpCode::IndexExpression);
    emit(expr->var);
    for (auto &indices : expr->indices_group) {
      emit(indices.exprs);
    }
    emit(expr->ret_shape);
  }

  void visit(MatrixExpression *expr) override {
    if (expr->has_repeated_operand()) {
      emit(ExprOpCode::RepeatedMatrixOperand);
      emit(expr->dt);
      emit(expr->elements.front());
      return;
    }
    emit(ExprOpCode::MatrixExpression);
    emit(expr->dt);
    for (auto elt : expr->elements) {
      emit(elt);
    }
  }

  void visit(RangeAssumptionExpression *expr) override {
    emit(ExprOpCode::RangeAssumptionExpression);
    emit(expr->input);
    emit(expr->base);
    emit(expr->low);
    emit(expr->high);
  }

  void visit(LoopUniqueExpression *expr) override {
    emit(ExprOpCode::LoopUniqueExpression);
    emit(expr->input);
    emit(expr->covers);
  }

  void visit(IdExpression *expr) override {
    emit(ExprOpCode::IdExpression);
    emit(expr->id);
  }

  void visit(AtomicOpExpression *expr) override {
    emit(ExprOpCode::AtomicOpExpression);
    emit(expr->op_type);
    emit(expr->dest);
    emit(expr->val);
  }

  void visit(SNodeOpExpression *expr) override {
    emit(ExprOpCode::SNodeOpExpression);
    emit(expr->op_type);
    emit(expr->snode);
    emit(expr->indices.exprs);
    emit(expr->values);
  }

  void visit(ConstExpression *expr) override {
    emit(ExprOpCode::ConstExpression);
    emit(expr->val);
  }

  void visit(ExternalTensorShapeAlongAxisExpression *expr) override {
    emit(ExprOpCode::ExternalTensorShapeAlongAxisExpression);
    emit(expr->ptr);
    emit(expr->axis);
  }

  void visit(ExternalTensorBasePtrExpression *expr) override {
    emit(ExprOpCode::ExternalTensorBasePtrExpression);
    emit(expr->ptr);
    if (portable_leaf_)
      emit(expr->is_grad);
  }

  void visit(FrontendFuncCallStmt *expr) override {
    emit(StmtOpCode::FrontendFuncCallStmt);
    emit(expr->func->is_inline_template());
    emit(expr->func);
    emit(expr->args.exprs);
  }

  void visit(MeshPatchIndexExpression *expr) override {
    emit(ExprOpCode::MeshPatchIndexExpression);
  }

  void visit(MeshRelationAccessExpression *expr) override {
    emit(ExprOpCode::MeshRelationAccessExpression);
    if (expr->neighbor_idx) {
      emit(MeshRelationAccessType::Access);
      emit(expr->neighbor_idx);
    } else {
      emit(MeshRelationAccessType::Size);
    }
    emit(expr->mesh);
    emit(expr->to_type);
    emit(expr->mesh_idx);
  }

  void visit(MeshIndexConversionExpression *expr) override {
    emit(ExprOpCode::MeshIndexConversionExpression);
    emit(expr->mesh);
    emit(expr->idx_type);
    emit(expr->idx);
    emit(expr->conv_type);
  }

  void visit(ReferenceExpression *expr) override {
    emit(ExprOpCode::ReferenceExpression);
    emit(expr->var);
  }

  void visit(DynamicSharedPtrExpression *expr) override {
    emit(ExprOpCode::DynamicSharedPtrExpression);
    emit(expr->allocation_id);
    emit(expr->element_type);
    emit(expr->shape.exprs);
    emit(expr->offset);
  }

  void visit(GetElementExpression *expr) override {
    emit(ExprOpCode::GetElementExpression);
    emit(expr->src);
    emit(expr->index);
  }

  void visit(Block *block) override {
    emit(StmtOpCode::EnterBlock);
    emit(static_cast<std::size_t>(block->statements.size()));
    if (const auto *callable = block->parent_callable();
        callable && callable->argument_initialization_size != 0) {
      emit(StmtOpCode::ArgumentInitialization);
      emit(callable->argument_initialization_size);
    }
    for (auto &stmt : block->statements) {
      emit(stmt.get());
    }
    emit(StmtOpCode::StopGrad);
    emit(block->stop_gradients);
    emit(StmtOpCode::ExitBlock);
  }

  void visit(FrontendExprStmt *stmt) override {
    emit(StmtOpCode::FrontendExprStmt);
    emit(stmt->val);
  }

  void visit(FrontendBreakStmt *stmt) override {
    emit(StmtOpCode::FrontendBreakStmt);
  }

  void visit(FrontendContinueStmt *stmt) override {
    emit(StmtOpCode::FrontendContinueStmt);
  }

  void visit(FrontendAssignStmt *stmt) override {
    emit(StmtOpCode::FrontendAssignStmt);
    emit(stmt->lhs);
    emit(stmt->rhs);
  }

  void visit(FrontendAllocaStmt *stmt) override {
    emit(StmtOpCode::FrontendAllocaStmt);
    emit(stmt->ident);
    emit(stmt->is_shared);
  }

  void visit(FrontendAssertStmt *stmt) override {
    emit(StmtOpCode::FrontendAssertStmt);
    emit(stmt->cond);
    emit(stmt->text);
    emit(stmt->args);
  }

  void visit(FrontendSNodeOpStmt *stmt) override {
    emit(StmtOpCode::FrontendSNodeOpStmt);
    emit(stmt->op_type);
    emit(stmt->snode);
    emit(stmt->indices.exprs);
    emit(stmt->val);
  }

  void visit(FrontendIfStmt *stmt) override {
    emit(StmtOpCode::FrontendIfStmt);
    emit(stmt->condition);
    std::uint8_t branch_count = 0;
    if (stmt->true_statements) {
      ++branch_count;
    }
    if (stmt->false_statements) {
      ++branch_count;
    }
    emit(branch_count);
    if (portable_leaf_ && branch_count == 1)
      emit(bool(stmt->true_statements));
    if (stmt->true_statements) {
      emit(stmt->true_statements.get());
    }
    if (stmt->false_statements) {
      emit(stmt->false_statements.get());
    }
  }

  void visit(FrontendPrintStmt *stmt) override {
    emit(StmtOpCode::FrontendPrintStmt);
    emit(static_cast<std::size_t>(stmt->contents.size()));
    for (const auto &c : stmt->contents) {
      emit(static_cast<std::uint8_t>(c.index()));
      if (std::holds_alternative<Expr>(c)) {
        emit(std::get<Expr>(c));
      } else {
        emit(std::get<std::string>(c));
      }
    }
    for (const auto &f : stmt->formats) {
      emit(static_cast<std::uint8_t>(f.has_value()));
      if (f.has_value()) {
        emit(f.value());
      } else {
        emit(0);
      }
    }
  }

  void visit(FrontendFuncDefStmt *stmt) override {
    emit(StmtOpCode::FrontendFuncDefStmt);
    emit(stmt->body.get());
  }

  void visit(FrontendWhileStmt *stmt) override {
    emit(StmtOpCode::FrontendWhileStmt);
    emit(stmt->ray_query_filter);
    emit(stmt->cond);
    emit(stmt->body.get());
  }

  void visit(FrontendForStmt *stmt) override {
    emit(StmtOpCode::FrontendForStmt);
    if (stmt->snode) {
      emit(ForLoopType::StructForOnSNode);
      emit(stmt->snode);
    } else if (stmt->external_tensor) {
      emit(ForLoopType::StructForOnExternalTensor);
      emit(stmt->external_tensor);
    } else if (stmt->mesh) {
      emit(ForLoopType::MeshFor);
      emit(stmt->element_type);
      emit(stmt->mesh);
    } else {
      emit(ForLoopType::RangeFor);
      emit(stmt->begin);
      emit(stmt->end);
    }
    emit(stmt->loop_var_ids);
    emit(stmt->is_bit_vectorized);
    emit(portable_leaf_ ? stmt->requested_cpu_threads : stmt->num_cpu_threads);
    emit(stmt->strictly_serialized);
    emit(stmt->mem_access_opt);
    emit(stmt->block_dim);
    emit(stmt->model_block_dim);
    emit(stmt->one_to_one);
    emit(stmt->body.get());
  }

  void visit(FrontendReturnStmt *stmt) override {
    emit(StmtOpCode::FrontendReturnStmt);
    emit(stmt->values.exprs);
  }

  void visit(FrontendExternalFuncStmt *stmt) override {
    // Note: The result of serializing FrontendExternalFuncStmt is not parsable
    // now
    emit(StmtOpCode::FrontendExternalFuncStmt);
    if (stmt->so_func != nullptr) {
      emit(ExternalFuncType::SO);
    } else if (!stmt->asm_source.empty()) {
      emit(ExternalFuncType::ASM);
      emit(stmt->asm_source);
    } else {
      emit(ExternalFuncType::BC);
      emit(stmt->bc_filename);
      emit(stmt->bc_funcname);
    }
    emit(stmt->args);
    emit(stmt->outputs);
  }

  static void run(IRNode *ast,
                  std::ostream *os,
                  std::vector<int> *source_tree_ids) {
    ASTSerializer serializer(os, source_tree_ids != nullptr);
    ast->accept(&serializer);
    if (os) {
      serializer.emit_dependencies();
    }
    if (source_tree_ids) {
      source_tree_ids->assign(serializer.source_tree_ids_.begin(),
                              serializer.source_tree_ids_.end());
    }
  }

  static bool portable_leaf(IRNode *ast, std::ostream &out,
                            std::vector<Function *> *callees) {
    ASTSerializer serializer(&out, true);
    serializer.portable_leaf_ = true;
    ast->accept(&serializer);
    if ((!callees && !serializer.real_funcs_in_id_order_.empty()) ||
        !serializer.source_tree_ids_.empty() || !serializer.snode_tree_roots_.empty())
      return false;
    if (callees)
      callees->swap(serializer.real_funcs_in_id_order_);
    serializer.emit_dependencies();
    return true;
  }

 private:
  bool portable_leaf_{false};
  void emit_dependencies() {
    // Match the IDs emitted at call sites. Pointer order varies between
    // processes and can also alias kernels with different call orders.
    emit(real_funcs_in_id_order_.size());
    for (auto *func : real_funcs_in_id_order_) {
      if (auto &ast_str = func->try_get_ast_serialization_data();
          ast_str.has_value()) {
        emit_bytes(ast_str->c_str(), ast_str->size());
      }
    }

    // Serialize snode_trees(Temporary: using offline-cache-key of SNode)
    // Note: The result of serializing snode_tree_roots_ is not parsable now
    emit(static_cast<std::size_t>(snode_tree_roots_.size()));
    for (const auto *snode : snode_tree_roots_) {
      std::string key;
      if (snode_key_cache_.find(snode) == snode_key_cache_.end()) {
        key = get_hashed_offline_cache_key_of_snode(snode);
        snode_key_cache_[snode] = key;
      } else {
        key = snode_key_cache_[snode];
      }
      snode_key_cache_[snode] = key;
      emit_bytes(key.c_str(), key.size());
    }

    // Dump string-pool
    emit(static_cast<std::size_t>(string_pool_.size()));
    emit_bytes(string_pool_.data(), string_pool_.size());
  }

  template <typename T>
  void emit_pod(const T &val) {
    static_assert(std::is_pod<T>::value);
    if (os_) {
      os_->write((const char *)&val, sizeof(T));
    }
  }

  void emit_bytes(const char *bytes, std::size_t len) {
    if (!os_ || !bytes)
      return;
    os_->write(bytes, len);
  }

  template <typename T>
  void emit(const std::vector<T> &v) {
    emit(static_cast<std::size_t>(v.size()));
    for (const auto &e : v) {
      emit(e);
    }
  }

  template <typename K, typename V>
  void emit(const std::unordered_map<K, V> &map) {
    emit(static_cast<std::size_t>(map.size()));
    for (const auto &[k, v] : map) {
      emit(k);
      emit(v);
    }
  }

  template <typename T1, typename T2>
  void emit(const std::pair<T1, T2> &pair) {
    emit(pair.first);
    emit(pair.second);
  }

  template <typename K, typename V>
  void emit(const std::map<K, V> &map) {
    emit(static_cast<std::size_t>(map.size()));
    for (const auto &[k, v] : map) {
      emit(k);
      emit(v);
    }
  }

  void emit(const std::string &str) {
    if (!os_) {
      return;
    }
    std::size_t size = str.size();
    std::size_t offset = string_pool_.size();
    string_pool_.insert(string_pool_.end(), str.begin(), str.end());
    emit(size);
    emit(offset);
  }

  void emit(Function *func) {
    TI_ASSERT(func);
    TI_ERROR_IF(func->definition_retired(),
                "Cannot compile a retired function definition after its "
                "SNodeTree was destroyed; rebuild the function/kernel.");
    auto iter = real_funcs_.find(func);
    if (iter != real_funcs_.end()) {
      emit(iter->second);
    } else {
      if (collect_source_) {
        const auto &ids = func->source_snode_tree_dependencies();
        source_tree_ids_.insert(ids.begin(), ids.end());
      }
      auto [iter, ok] = real_funcs_.insert({func, real_funcs_.size()});
      TI_ASSERT(ok);
      real_funcs_in_id_order_.push_back(func);
      emit(iter->second);
    }
  }

  void emit(const TypedConstant &val) {
    if (!os_) {
      return;
    }
    emit(val.dt);
    if (!val.dt->is_primitive(PrimitiveTypeID::unknown)) {
      emit(val.stringify());
    }
  }

  void emit(const SNode *snode) {
    if (snode) {
      if (collect_source_) {
        source_tree_ids_.insert(snode->get_snode_tree_id());
      }
      if (!os_) {
        return;
      }
      emit(static_cast<std::size_t>(snode->get_snode_tree_id()));
      emit(static_cast<std::size_t>(snode->id));
      // Older SPIR-V may use a 64-bit OpBitField*Extract. Version the
      // packed field access, leaving unrelated fields in this tree reusable.
      if (snode->is_bit_level && snode->parent &&
          snode->parent->physical_type &&
          data_type_bits(snode->parent->physical_type) == 64) {
        emit(std::string("packed-extract64-v2"));
      }
      const auto *root = snode->get_root();
      snode_tree_roots_.push_back(root);
    } else {
      emit(std::numeric_limits<std::size_t>::max());
      emit(std::numeric_limits<std::size_t>::max());
    }
  }

  void emit(const mesh::MeshLocalRelation &r) {
    emit(r.fixed);
    emit(r.value);
    emit(r.patch_offset);
    emit(r.offset);
  }

  void emit(mesh::Mesh *mesh) {
    TI_ASSERT(mesh);
    emit(mesh->num_patches);
    emit(mesh->num_elements);
    emit(mesh->patch_max_element_num);
    emit(mesh->owned_offset);
    emit(mesh->total_offset);
    emit(mesh->index_mapping);
    emit(mesh->relations);
  }

  void emit(const Identifier &ident) {
    emit(ident.id);
  }

  void emit(const DataType &type) {
    if (!os_) {
      return;
    }
    if (auto *p = type->cast<PrimitiveType>()) {
      emit(p->type);
    } else {
      auto type_str = type->to_string();
      emit(type_str);
    }
  }

  void emit(IRNode *ir) {
    TI_ASSERT(ir);
    ir->accept(this);
  }

  void emit(const Expr &expr) {
    if (expr) {
      emit(expr.const_value);
      emit(expr.atomic);
      auto *e = expr.expr.get();
      // Frontend clones share expressions. The last FlattenContext's
      // statement may already be destroyed and is never a source operand.
      // Preserve the representation of an expression before first lowering.
      emit(StmtOpCode::NIL);
      emit(e->attributes);
      emit(e->ret_type);
      expr.expr->accept(this);
    } else {
      emit(ExprOpCode::NIL);
    }
  }

  void emit(Stmt *stmt) {
    if (stmt) {
      emit(stmt->get_operands());
      emit(stmt->erased);
      emit(stmt->fields_registered);
      emit(stmt->ret_type);
      stmt->accept(this);
    } else {
      emit(StmtOpCode::NIL);
    }
  }

  void emit(std::size_t size) {
    emit_pod(size);
  }

  void emit(std::uint8_t u8) {
    emit_pod(u8);
  }

  void emit(int i) {
    emit_pod(i);
  }

  void emit(bool v) {
    emit_pod(v);
  }

  void emit(const MemoryAccessOptions &mem_access_options) {
    auto all_options = mem_access_options.get_all();
    emit(static_cast<std::size_t>(all_options.size()));
    for (const auto &[snode, options] : all_options) {
      emit(snode);
      emit(static_cast<std::size_t>(options.size()));
      for (auto e : options) {
        emit(e);
      }
    }
  }

#define DEFINE_EMIT_ENUM(EnumType) \
  void emit(EnumType type) {       \
    emit_pod(type);                \
  }

  DEFINE_EMIT_ENUM(ExprOpCode);
  DEFINE_EMIT_ENUM(StmtOpCode);
  DEFINE_EMIT_ENUM(PrimitiveTypeID);
  DEFINE_EMIT_ENUM(UnaryOpType);
  DEFINE_EMIT_ENUM(BinaryOpType);
  DEFINE_EMIT_ENUM(TernaryOpType);
  DEFINE_EMIT_ENUM(AtomicOpType);
  DEFINE_EMIT_ENUM(SNodeOpType);
  DEFINE_EMIT_ENUM(ForLoopType);
  DEFINE_EMIT_ENUM(SNodeAccessFlag);
  DEFINE_EMIT_ENUM(MeshRelationAccessType);
  DEFINE_EMIT_ENUM(ExternalFuncType);
  DEFINE_EMIT_ENUM(TextureOpType);
  DEFINE_EMIT_ENUM(mesh::MeshElementType);
  DEFINE_EMIT_ENUM(mesh::MeshRelationType);
  DEFINE_EMIT_ENUM(mesh::ConvType);
  DEFINE_EMIT_ENUM(SNodeGradType);
  DEFINE_EMIT_ENUM(BufferFormat);

#undef DEFINE_EMIT_ENUM

  std::ostream *os_{nullptr};
  bool collect_source_{false};
  std::set<int> source_tree_ids_;
  std::vector<const SNode *> snode_tree_roots_;
  std::unordered_map<const SNode *, std::string> snode_key_cache_;
  std::map<Function *, std::size_t> real_funcs_;
  std::vector<Function *> real_funcs_in_id_order_;
  std::vector<char> string_pool_;
};

}  // namespace

void gen_offline_cache_key(IRNode *ast,
                           std::ostream *os,
                           std::vector<int> *source_tree_ids) {
  ASTSerializer::run(ast, os, source_tree_ids);
}

bool serialize_portable_leaf(IRNode *ast, std::ostream &out,
                             std::vector<Function *> *callees) {
  return ASTSerializer::portable_leaf(ast, out, callees);
}

std::vector<int> irpass::analysis::gather_frontend_snode_tree_dependencies(
    IRNode &ir) {
  std::vector<int> ids;
  ASTSerializer::run(&ir, nullptr, &ids);
  return ids;
}

}  // namespace taichi::lang
