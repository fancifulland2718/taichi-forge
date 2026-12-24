#pragma once

namespace llvm {
class Module;
}

namespace taichi::lang::LLVM {
class CompiledKernelData;

// Associate the synchronous ORC or PTX emission with this exact registration.
// Nested work on any other module or thread follows the normal compiler path.
class RegistrationObject {
 public:
  RegistrationObject(const llvm::Module *module,
                     const CompiledKernelData &compiled)
      : module_(module), compiled_(compiled), previous_(current_) {
    current_ = this;
  }
  RegistrationObject(const RegistrationObject &) = delete;
  RegistrationObject &operator=(const RegistrationObject &) = delete;
  ~RegistrationObject() {
    current_ = previous_;
  }

  static const CompiledKernelData *lookup(const llvm::Module *module) {
    return current_ && current_->module_ == module ? &current_->compiled_
                                                   : nullptr;
  }

 private:
  const llvm::Module *module_;
  const CompiledKernelData &compiled_;
  const RegistrationObject *previous_;
  static inline thread_local const RegistrationObject *current_{nullptr};
};

}  // namespace taichi::lang::LLVM
