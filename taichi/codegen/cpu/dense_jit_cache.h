#pragma once

#include <algorithm>
#include <map>
#include <mutex>

#include "taichi/codegen/llvm/llvm_compiled_data.h"
#include "taichi/runtime/llvm/aot_artifact_integrity.h"
#include "taichi/runtime/llvm/aot_snode_relocation.h"
#include "taichi/runtime/llvm/llvm_module_codec.h"
#include "taichi/runtime/llvm/llvm_module_options.h"
#include "taichi/system/profiler.h"

namespace taichi::lang::LLVM {

// One compiler owns only immutable, unbound bitcode. Every invocation still
// lowers its own AST, builds task metadata and acquires its own executable.
class DenseJitCache {
 public:
  template <class Optimize>
  bool try_optimize(LLVMCompiledKernel &linked,
                    const std::vector<int> &trees,
                    const CompileConfig &config,
                    Optimize optimize) {
    // Avoid round-tripping small kernels. This threshold affects cost only.
    if (trees.empty() || linked.module->getInstructionCount() < 1024 ||
        !linked.module->getFunction(kRoot) ||
        linked.module->getNamedGlobal(aot_tree_id_symbol(0)))
      return false;
    for (const auto &task : linked.tasks)
      if ((task.task_type != OffloadedTaskType::range_for &&
           task.task_type != OffloadedTaskType::serial) ||
          task.sparse_list_op || task.may_mutate_sparse_topology)
        return false;

    // Identified types belong to a context, not a module. Never rename a
    // type in the caller's context, which can also own unrelated kernels.
    TI_COMPILE_PROFILER("cpp.compile.llvm.dense_jit");
    auto context = std::make_shared<llvm::LLVMContext>();
    std::map<int, int> bindings;
    std::string key;
    auto module = [&]() -> std::unique_ptr<llvm::Module> {
      TI_COMPILE_PROFILER("cpp.compile.llvm.dense_jit_identity");
      auto copy = decode(encode(*linked.module), *context);
      if (!copy || !canonicalize(*copy, linked.tasks, trees, bindings))
        return nullptr;
      LLVMModuleOptions::from_config(config).write(*copy);
      key = aot_artifact_sha256(encode(*copy));
      return copy;
    }();
    if (!module)
      return false;

    if (auto bytes = find(key)) {
      TI_COMPILE_PROFILER("cpp.compile.llvm.dense_jit_reuse");
      module = decode(*bytes, *context);
      if (!module)
        return false;
    } else {
      optimize(module.get());
      record(key, encode(*module));
    }
    // No resource address, execution handle or generation crosses this
    // boundary. Resolve in the new module before normal cache/registration.
    resolve_aot_tree_ids(*module, bindings);
    for (size_t i = 0; i < linked.tasks.size(); ++i) {
      auto *entry = module->getFunction(entry_name(i));
      if (!entry)
        return false;
      entry->setName(linked.tasks[i].name);
      if (entry->getName() != linked.tasks[i].name)
        return false;
    }
    linked.module = std::move(module);
    linked.module_context_owner = std::move(context);
    return true;
  }

 private:
  static constexpr auto kRoot = "LLVMRuntime_get_snode_tree_root_unchecked";

  static std::string entry_name(size_t i) {
    return "__ti_dense_entry_" + std::to_string(i);
  }

  static bool canonicalize(llvm::Module &module,
                           const std::vector<OffloadedTask> &tasks,
                           const std::vector<int> &trees,
                           std::map<int, int> &bindings) {
    auto *root = module.getFunction(kRoot);
    if (!root || !root->hasLocalLinkage() || root->use_empty() ||
        !module.getModuleInlineAsm().empty())
      return false;
    for (auto &global : module.globals())
      if (global.getName().starts_with(kAotTreeIdPrefix))
        return false;
    for (size_t i = 0; i < tasks.size(); ++i) {
      auto *entry = module.getFunction(tasks[i].name);
      if (!entry || !entry->use_empty() || module.getNamedValue(entry_name(i)))
        return false;
      entry->setName(entry_name(i));
    }
    for (auto *type : module.getIdentifiedStructTypes())
      type->setName("");

    // Assign slots in instruction order, preserving repeated uses and
    // distinct trees. Do not rewrite matching integers in arithmetic,
    // offsets, loop bounds or any other calls.
    std::map<int, int> slots;
    size_t uses = 0;
    for (auto &function : module)
      for (auto &block : function)
        for (auto &inst : block) {
          auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
          if (!call || call->getCalledFunction() != root ||
              call->arg_size() != 2)
            continue;
          auto *id = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
          if (!id || !id->getType()->isIntegerTy(32))
            return false;
          const int tree = id->getSExtValue();
          if (!std::binary_search(trees.begin(), trees.end(), tree))
            return false;
          const int slot = slots.emplace(tree, slots.size()).first->second;
          bindings.emplace(slot, tree);
          llvm::IRBuilder<> builder(call);
          call->setArgOperand(1, emit_aot_tree_id(module, builder, slot, false));
          ++uses;
        }
    return uses == root->getNumUses() && slots.size() == trees.size();
  }

  static std::string encode(const llvm::Module &module) {
    std::string bytes;
    llvm::raw_string_ostream out(bytes);
    encode_llvm_module(module, out, LLVMModuleEncoding::bitcode);
    return bytes;
  }

  static std::unique_ptr<llvm::Module> decode(const std::string &bytes,
                                              llvm::LLVMContext &context) {
    auto result = decode_llvm_module(llvm::MemoryBufferRef(bytes, "dense_jit"),
                                     context, LLVMModuleEncoding::bitcode);
    if (!result) {
      llvm::consumeError(result.takeError());
      return nullptr;
    }
    return std::move(*result);
  }

  std::shared_ptr<const std::string> find(const std::string &key) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(key);
    return it == entries_.end() ? nullptr : it->second;
  }

  void record(const std::string &key, std::string bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (entries_.size() >= 128 || bytes.size() > remaining_ ||
        entries_.count(key))
      return;
    remaining_ -= bytes.size();
    entries_.emplace(key, std::make_shared<const std::string>(std::move(bytes)));
  }

  std::mutex mutex_;
  size_t remaining_{16u << 20};
  std::map<std::string, std::shared_ptr<const std::string>> entries_;
};

}  // namespace taichi::lang::LLVM
