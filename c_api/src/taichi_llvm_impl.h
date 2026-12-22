#pragma once
#ifdef TI_WITH_LLVM

#include "taichi_core_impl.h"

#ifdef TI_WITH_CUDA
#include "taichi/platform/cuda/detect_cuda.h"
#endif

namespace taichi::lang {
class LlvmRuntimeExecutor;
struct CompileConfig;
struct NativePreparationContext;
}  // namespace taichi::lang

namespace capi {

class LlvmRuntime : public Runtime {
 public:
  LlvmRuntime(taichi::Arch arch);
  LlvmRuntime(taichi::lang::LlvmRuntimeExecutor &executor,
              taichi::uint64 *result_buffer);
  virtual ~LlvmRuntime();

  void check_runtime_error();
  // For the final Dense handle only. Domain users still retire by dependency.
  void wait_for_dense_root();
  void set_debug_mode(bool enabled) { debug_ = enabled; }
  taichi::lang::Device &get() override;
  void prepare_cpu_scheduler(taichi::lang::NativePreparationContext &context);
  std::pair<const taichi::lang::StructType *, std::size_t>
  resolve_argpack_type(const taichi::lang::StructType *type,
                       const std::string &layout);

 private:
  std::size_t compile_dense_snode_layout(taichi::lang::SNode &root) override;
  std::pair<taichi::lang::DeviceAllocation, std::shared_ptr<void>>
  allocate_dense_snode_storage(std::size_t size) override;
  /* Internally used interfaces */
  TiAotModule load_aot_module(const char *module_path) override;
  TiMemory allocate_memory(
      const taichi::lang::Device::AllocParams &params) override;

  void buffer_copy(const taichi::lang::DevicePtr &dst,
                   const taichi::lang::DevicePtr &src,
                   size_t size) override;

  void flush() override;

  void wait() override;
  void wait_impl(bool include_domains);

 private:
  std::unique_ptr<taichi::lang::CompileConfig> cfg_{nullptr};
  std::unique_ptr<taichi::lang::LlvmRuntimeExecutor> owned_executor_;
  taichi::lang::LlvmRuntimeExecutor *executor_{nullptr};
  taichi::uint64 *result_buffer{nullptr};
  bool debug_{false};
};

}  // namespace capi

#endif  // TI_WITH_LLVM
