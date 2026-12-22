#include "taichi/codegen/llvm/struct_llvm.h"

#include "llvm/IR/Verifier.h"
#include "llvm/IR/IRBuilder.h"

#include "taichi/ir/ir.h"
#include "taichi/ir/snode_hash_utils.h"
#include "taichi/struct/struct.h"
#include "taichi/util/file_sequence_writer.h"

namespace taichi::lang {

StructCompilerLLVM::StructCompilerLLVM(Arch arch,
                                       const CompileConfig &config,
                                       TaichiLLVMContext *tlctx,
                                       std::unique_ptr<llvm::Module> &&module,
                                       int snode_tree_id)
    : LLVMModuleBuilder(std::move(module), tlctx),
      arch_(arch),
      config_(config),
      tlctx_(tlctx),
      llvm_ctx_(tlctx_->get_this_thread_context()),
      snode_tree_id_(snode_tree_id) {
}

StructCompilerLLVM::StructCompilerLLVM(Arch arch,
                                       LlvmProgramImpl *prog,
                                       std::unique_ptr<llvm::Module> &&module,
                                       int snode_tree_id)
    : StructCompilerLLVM(arch,
                         *prog->config,
                         prog->get_llvm_context(),
                         std::move(module),
                         snode_tree_id) {
}

void StructCompilerLLVM::generate_types(SNode &snode) {
  TI_AUTO_PROF;
  build_node_type(snode, tlctx_->get_data_layout(), nullptr);
}

void StructCompilerLLVM::build_node_type(SNode &snode,
                                         const llvm::DataLayout &layout,
                                         NodeTypes *local_types) {
  auto type = snode.type;
  if (snode.is_bit_level)
    return;
  llvm::Type *node_type = nullptr;

  auto ctx = llvm_ctx_;
  TI_ASSERT(ctx == tlctx_->get_this_thread_context());

  // create children type that supports forking...

  std::vector<llvm::Type *> ch_types;
  for (int i = 0; i < snode.ch.size(); i++) {
    if (!snode.ch[i]->is_bit_level) {
      // Bit-level SNodes do not really have a corresponding LLVM type
      auto *child = snode.ch[i].get();
      ch_types.push_back(local_types ? local_types->at(child)
                                     : get_llvm_node_type(module.get(), child));
    }
  }

  // Layouts have structural identity; resource identity stays in the tree and
  // its accessor symbols. Identified types survive module retirement in the
  // LLVMContext, so creating one per SNode retains every historical layout.
  auto ch_type = llvm::StructType::get(*ctx, ch_types);

  snode.cell_size_bytes = layout.getTypeAllocSize(ch_type);

  for (int i = 0; i < snode.ch.size(); i++) {
    if (!snode.ch[i]->is_bit_level) {
      snode.ch[i]->offset_bytes_in_parent_cell =
          layout.getStructLayout(ch_type)->getElementOffset(i);
    }
  }

  llvm::Type *body_type = nullptr, *aux_type = nullptr;
  if (type == SNodeType::dense || type == SNodeType::bitmasked) {
    TI_ASSERT(snode._morton == false);
    body_type = llvm::ArrayType::get(ch_type, snode.max_num_elements());
    if (type == SNodeType::bitmasked) {
      aux_type = llvm::ArrayType::get(llvm::Type::getInt32Ty(*llvm_ctx_),
                                      (snode.max_num_elements() + 31) / 32);
    }
  } else if (type == SNodeType::root) {
    body_type = ch_type;
  } else if (type == SNodeType::place) {
    body_type = tlctx_->get_data_type(snode.dt);
  } else if (type == SNodeType::bit_struct) {
    if (!arch_is_cpu(arch_)) {
      TI_ERROR_IF(data_type_bits(snode.physical_type) < 32,
                  "bit_struct physical type must be at least 32 bits on "
                  "non-CPU backends.");
    }
    body_type = tlctx_->get_data_type(snode.physical_type);
  } else if (type == SNodeType::quant_array) {
    // A quant array SNode should have only one child
    TI_ASSERT(snode.ch.size() == 1);
    auto &ch = snode.ch[0];
    Type *ch_type = ch->dt;
    if (!arch_is_cpu(arch_)) {
      TI_ERROR_IF(data_type_bits(snode.physical_type) <= 16,
                  "quant_array physical type must be at least 32 bits on "
                  "non-CPU backends.");
    }
    snode.dt = TypeFactory::get_instance().get_quant_array_type(
        snode.physical_type, ch_type, snode.num_cells_per_container);

    DataType container_primitive_type(snode.physical_type);
    body_type = tlctx_->get_data_type(container_primitive_type);
  } else if (type == SNodeType::pointer) {
    // mutex
    aux_type = llvm::ArrayType::get(llvm::PointerType::getInt64Ty(*ctx),
                                    snode.max_num_elements());
    body_type = llvm::ArrayType::get(llvm::PointerType::get(*ctx, 0),
                                     snode.max_num_elements());
  } else if (type == SNodeType::hash) {
    TI_ERROR_IF(!(arch_is_cpu(arch_) || arch_ == Arch::cuda),
                "Hash SNode is currently implemented only on CPU and CUDA "
                "backends.");
    auto capacity = get_hash_snode_capacity(snode);
    auto i32_type = llvm::Type::getInt32Ty(*ctx);
    auto state_type = llvm::ArrayType::get(i32_type, capacity);
    auto key_type = llvm::ArrayType::get(i32_type, capacity);
    std::vector<llvm::Type *> aux_fields = {state_type, key_type, i32_type,
                                            i32_type};
    if (config_.hash_snode_active_list) {
      aux_fields.push_back(llvm::ArrayType::get(i32_type, capacity));
      aux_fields.push_back(i32_type);
    }
    if (config_.hash_snode_diagnostics || config_.hash_snode_active_list) {
      aux_fields.push_back(i32_type);
    }
    aux_type = llvm::StructType::get(*ctx, aux_fields);
    if (hash_snode_uses_compact_child_pool(
            snode, config_.hash_snode_compact_child_pool)) {
      auto pool_capacity =
          static_cast<uint64_t>(get_hash_snode_expected_active(snode));
      body_type = llvm::StructType::get(
          *ctx, {llvm::ArrayType::get(i32_type, capacity), i32_type, i32_type,
                 llvm::ArrayType::get(i32_type, (pool_capacity + 31) / 32),
                 llvm::ArrayType::get(ch_type, pool_capacity)});
    } else {
      body_type = llvm::ArrayType::get(ch_type, capacity);
    }
  } else if (type == SNodeType::dynamic) {
    // mutex and n (number of elements)
    aux_type =
        llvm::StructType::get(*ctx, {llvm::PointerType::getInt32Ty(*ctx),
                                     llvm::PointerType::getInt32Ty(*ctx)});
    body_type = llvm::PointerType::get(*ctx, 0);
  } else {
    TI_P(snode.type_name());
    TI_NOT_IMPLEMENTED;
  }
  if (aux_type != nullptr) {
    node_type = llvm::StructType::get(*ctx, {aux_type, body_type});
  } else {
    node_type = body_type;
  }

  TI_ASSERT(node_type != nullptr);
  TI_ASSERT(body_type != nullptr);

  if (local_types) {
    local_types->emplace(&snode, node_type);
    return;
  }

  // The uniquely named declaration carries the SNode-to-layout mapping.
  // Its return type is structural as well, allowing repeated layouts to reuse
  // types after the declarations and their modules have been retired.
  auto stub = llvm::StructType::get(
      *ctx,
      {node_type, body_type, aux_type ? aux_type : llvm::Type::getInt8Ty(*ctx),
       // aux_type might be null
       ch_type});

  // Create a dummy function in the module with the type stub as return type
  // so that the type is referenced in the module
  auto ft = llvm::FunctionType::get(stub, false);
  create_function(ft, type_stub_name(&snode) + "_func");
}

void StructCompilerLLVM::generate_refine_coordinates(SNode *snode) {
  TI_AUTO_PROF;
  auto coord_type = get_runtime_type("PhysicalCoordinates");
  auto coord_type_ptr = llvm::PointerType::get(coord_type, 0);

  auto ft = llvm::FunctionType::get(
      llvm::Type::getVoidTy(*llvm_ctx_),
      {coord_type_ptr, coord_type_ptr, llvm::Type::getInt32Ty(*llvm_ctx_)},
      false);

  auto func = create_function(ft, snode->refine_coordinates_func_name());

  auto bb = llvm::BasicBlock::Create(*llvm_ctx_, "entry", func);

  llvm::IRBuilder<> builder(bb, bb->begin());
  std::vector<llvm::Value *> args;

  for (auto &arg : func->args()) {
    args.push_back(&arg);
  }

  auto inp_coords = args[0];
  auto outp_coords = args[1];
  auto l = args[2];

  if (snode->type == SNodeType::hash) {
    for (int i = 0; i < taichi_max_num_indices; i++) {
      auto in = call(&builder, "PhysicalCoordinates_get_val", inp_coords,
                     tlctx_->get_constant(i));
      call(&builder, "PhysicalCoordinates_set_val", outp_coords,
           tlctx_->get_constant(i), in);
    }
    builder.CreateRetVoid();
    return;
  }

  for (int i = 0; i < taichi_max_num_indices; i++) {
    auto addition = tlctx_->get_constant(0);
    if (snode->extractors[i].shape > 1) {
      auto prev = tlctx_->get_constant(snode->extractors[i].acc_shape *
                                       snode->extractors[i].shape);
      auto next = tlctx_->get_constant(snode->extractors[i].acc_shape);
      // Use UDiv/URem instead of SDiv/SRem so that LLVM can optimize them
      // into bitwise operations when the divisor is a power of two.
      addition = builder.CreateUDiv(builder.CreateURem(l, prev), next);
    }
    auto in = call(&builder, "PhysicalCoordinates_get_val", inp_coords,
                   tlctx_->get_constant(i));
    in =
        builder.CreateMul(in, tlctx_->get_constant(snode->extractors[i].shape));
    auto added = builder.CreateAdd(in, addition);
    call(&builder, "PhysicalCoordinates_set_val", outp_coords,
         tlctx_->get_constant(i), added);
  }
  builder.CreateRetVoid();
}

void StructCompilerLLVM::generate_child_accessors(SNode &snode) {
  TI_AUTO_PROF;
  auto type = snode.type;
  stack.push_back(&snode);

  bool is_leaf = type == SNodeType::place;

  if (!is_leaf) {
    generate_refine_coordinates(&snode);
  }

  if (snode.parent != nullptr) {
    // create the get ch function
    auto parent = snode.parent;

    auto inp_type =
        llvm::PointerType::get(get_llvm_element_type(module.get(), parent), 0);

    auto ft =
        llvm::FunctionType::get(llvm::PointerType::get(*llvm_ctx_, 0),
                                {llvm::PointerType::get(*llvm_ctx_, 0)}, false);

    auto func = create_function(ft, snode.get_ch_from_parent_func_name());

    auto bb = llvm::BasicBlock::Create(*llvm_ctx_, "entry", func);

    llvm::IRBuilder<> builder(bb, bb->begin());
    std::vector<llvm::Value *> args;

    for (auto &arg : func->args()) {
      args.push_back(&arg);
    }
    llvm::Value *ret;
    ret = builder.CreateGEP(get_llvm_element_type(module.get(), parent),
                            builder.CreateBitCast(args[0], inp_type),
                            {tlctx_->get_constant(0),
                             tlctx_->get_constant(parent->child_id(&snode))},
                            "getch");

    builder.CreateRet(
        builder.CreateBitCast(ret, llvm::PointerType::get(*llvm_ctx_, 0)));
  }

  for (auto &ch : snode.ch) {
    if (!ch->is_bit_level)
      generate_child_accessors(*ch);
  }

  stack.pop_back();
}

std::string StructCompilerLLVM::type_stub_name(SNode *snode) {
  return snode->node_type_name + "_type_stubs";
}

void StructCompilerLLVM::run_layout(SNode &root, bool emit_stubs) {
  TI_AUTO_PROF;
  collect_snodes(root);
  // A standalone Dense group needs the same target ABI, but has no
  // accessors or later module consumer. Keep child types and LLVM's
  // computed struct offsets only for this bottom-up traversal.
  const auto layout = tlctx_->get_data_layout();
  NodeTypes local;
  if (!emit_stubs)
    local.reserve(snodes.size());
  for (auto it = snodes.rbegin(); it != snodes.rend(); ++it) {
    if (emit_stubs)
      generate_types(**it);
    else
      build_node_type(**it, layout, &local);
  }
  auto *node_type = emit_stubs ? get_llvm_node_type(module.get(), &root)
                               : local.at(&root);
  root_size = layout.getTypeAllocSize(node_type);
}

void StructCompilerLLVM::run(SNode &root) {
  run_layout(root);

  generate_child_accessors(root);

  if (config_.print_struct_llvm_ir) {
    static FileSequenceWriter writer("taichi_struct_llvm_ir_{:04d}.ll",
                                     "struct LLVM IR");
    writer.write(module.get());
  }

  for (const auto *snode : snodes) {
    TI_ERROR_IF(snode->runtime_local_id < 0,
                "LLVM SNode {} has no tree-local runtime id.", snode->id);
  }

  tlctx_->add_struct_module(std::move(module), root.get_snode_tree_id());
}

llvm::Type *StructCompilerLLVM::get_stub(llvm::Module *module,
                                         SNode *snode,
                                         uint32 index) {
  TI_ASSERT(module);
  TI_ASSERT(snode);
  auto *declaration =
      module->getFunction(type_stub_name(snode) + "_func");
  TI_ASSERT(declaration);
  auto *stub = llvm::dyn_cast<llvm::StructType>(declaration->getReturnType());
  TI_ASSERT(stub);
  TI_ASSERT(stub->getStructNumElements() == 4);
  TI_ASSERT(0 <= index && index < 4);
  auto type = stub->getContainedType(index);
  TI_ASSERT(type);
  return type;
}

llvm::Type *StructCompilerLLVM::get_llvm_node_type(llvm::Module *module,
                                                   SNode *snode) {
  return get_stub(module, snode, 0);
}

llvm::Type *StructCompilerLLVM::get_llvm_body_type(llvm::Module *module,
                                                   SNode *snode) {
  return get_stub(module, snode, 1);
}

llvm::Type *StructCompilerLLVM::get_llvm_aux_type(llvm::Module *module,
                                                  SNode *snode) {
  return get_stub(module, snode, 2);
}

llvm::Type *StructCompilerLLVM::get_llvm_element_type(llvm::Module *module,
                                                      SNode *snode) {
  return get_stub(module, snode, 3);
}

llvm::Function *StructCompilerLLVM::create_function(llvm::FunctionType *ft,
                                                    std::string func_name) {
  return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, func_name,
                                *module);
}

}  // namespace taichi::lang
