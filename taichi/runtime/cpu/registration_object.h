#pragma once

namespace llvm {
class Module;
}

namespace taichi::lang::LLVM {
class CompiledKernelData;
}

namespace taichi::lang::cpu {

// ORC requests the unlinked object synchronously during symbol lookup.
// Bind only this registration's module. Nested or asynchronous work on a
// different module/thread simply takes the normal compiler path.
class RegistrationObject {
 public:
  RegistrationObject(const llvm::Module *module,
                     const LLVM::CompiledKernelData &compiled)
      : module_(module), compiled_(compiled), previous_(current_) {
    current_ = this;
  }
  RegistrationObject(const RegistrationObject &) = delete;
  RegistrationObject &operator=(const RegistrationObject &) = delete;
  ~RegistrationObject() {
    current_ = previous_;
  }

  static const LLVM::CompiledKernelData *lookup(const llvm::Module *module) {
    return current_ && current_->module_ == module ? &current_->compiled_
                                                   : nullptr;
  }

 private:
  const llvm::Module *module_;
  const LLVM::CompiledKernelData &compiled_;
  const RegistrationObject *previous_;
  static inline thread_local const RegistrationObject *current_{nullptr};
};

}  // namespace taichi::lang::cpu
