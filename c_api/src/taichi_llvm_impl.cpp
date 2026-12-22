#ifdef TI_WITH_LLVM

#include "taichi_core_impl.h"
#include "taichi_llvm_impl.h"
#include "unified_aot_module.h"

#include "taichi/taichi_cpu.h"
#include "taichi/taichi_cuda.h"

#include "taichi/program/compile_config.h"
#include "taichi/program/runtime_fault.h"
#include "taichi/runtime/llvm/llvm_runtime_executor.h"
#include "taichi/runtime/llvm/llvm_aot_module_loader.h"
#include "taichi/runtime/cpu/kernel_launcher.h"
#include "taichi/rhi/cpu/cpu_device.h"
#include "taichi/runtime/native_operation_registry.h"

#ifdef TI_WITH_CUDA
#include "taichi/rhi/cuda/cuda_device.h"
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/runtime/cuda/kernel_launcher.h"
#endif

namespace capi {

LlvmRuntime::LlvmRuntime(taichi::Arch arch) : Runtime(arch) {
  cfg_ = std::make_unique<taichi::lang::CompileConfig>();
  cfg_->arch = arch;

  owned_executor_ =
      std::make_unique<taichi::lang::LlvmRuntimeExecutor>(*cfg_.get(), nullptr);
  executor_ = owned_executor_.get();

  // materialize_runtime() takes in a uint64_t** (pointer object's address) and
  // modifies the address it points to.
  //
  // Therefore we can't use host_result_buffer_.data() here,
  // since it returns a temporary copy of the internal data pointer,
  // thus we won't be able to modify the address where the std::array's data
  // pointer is pointing to.
  try {
    executor_->materialize_runtime(nullptr /*kNoProfiler*/, &result_buffer);
  } catch (const taichi::lang::BackendRuntimeError &error) {
    bool quarantine = true;
#ifdef TI_WITH_CUDA
    if (error.backend() == taichi::Arch::cuda) {
      quarantine = taichi::lang::classify_cuda_driver_error(error.backend_code()) ==
                   taichi::lang::BackendErrorClassification::kFatal;
      if (quarantine)
        taichi::lang::CUDAContext::record_runtime_failure(error);
    }
#endif
    // Initialization can fail before a runtime is published. A second CUDA
    // error from the executor's draining destructor would call terminate and
    // hide the original error. Recoverable failures can retire normally; only
    // failed contexts or unproven retirement retain their ownership closure.
    if (!quarantine) {
      try {
        executor_->finalize();
      } catch (...) {
        quarantine = true;
      }
    }
    if (quarantine) {
      (void)owned_executor_.release();
      (void)cfg_.release();
    }
    throw;
  }
  // This constructor owns the device. Borrowed runtimes keep the Program's
  // reporter and must not replace it with the temporary adapter's owner.
  get().set_backend_fault_reporter(runtime_fault_domain());
}

LlvmRuntime::LlvmRuntime(taichi::lang::LlvmRuntimeExecutor &executor,
                         taichi::uint64 *buffer)
    : Runtime(executor.get_config().arch),
      executor_(&executor),
      result_buffer(buffer),
      debug_(executor.get_config().debug) {
}

LlvmRuntime::~LlvmRuntime() {
  try {
    retire_execution_domains();
    retire_dense_groups();
  } catch (...) {
    // Failed drain cannot prove that domains stopped accessing the executor.
    // Preserve its finite allocation and referenced configuration on failure.
    abandon_dense_groups();
    (void)owned_executor_.release();
    (void)cfg_.release();
    return;
  }
  owned_executor_.reset();
  cfg_.reset();
}

void LlvmRuntime::check_runtime_error() {
  executor_->check_runtime_error(this->result_buffer);
}

taichi::lang::Device &LlvmRuntime::get() {
  taichi::lang::Device *device = executor_->get_compute_device();
  return *device;
}

std::pair<const taichi::lang::StructType *, std::size_t>
LlvmRuntime::resolve_argpack_type(const taichi::lang::StructType *type,
                                 const std::string &layout) {
  return executor_->get_llvm_context()->get_struct_type_with_data_layout(type,
                                                                        layout);
}

void LlvmRuntime::prepare_cpu_scheduler(
    taichi::lang::NativePreparationContext &context) {
  if (!taichi::arch_is_cpu(arch))
    return;
  context.cpu_thread_pool = executor_->get_cpu_thread_pool();
  context.cpu_max_threads =
      std::max(1, executor_->get_config().cpu_max_num_threads);
}

TiMemory LlvmRuntime::allocate_memory(
    const taichi::lang::Device::AllocParams &params) {
  taichi::lang::LLVMRuntime *llvm_runtime = executor_->get_llvm_runtime();
  taichi::lang::LlvmDevice *llvm_device = executor_->llvm_device();
  taichi::lang::DeviceAllocation devalloc =
      llvm_device->allocate_memory_runtime(
          {params, executor_->get_runtime_jit_module(), llvm_runtime,
           result_buffer, executor_->use_device_memory_pool()});

  return devalloc2devmem(*this, devalloc, params.size);
}

std::unique_ptr<taichi::lang::LLVM::KernelLauncher> make_llvm_aot_launcher(
    taichi::lang::LlvmRuntimeExecutor &executor) {
  const auto &config = executor.get_config();
  if (taichi::arch_is_cpu(config.arch)) {
    taichi::lang::cpu::KernelLauncher::Config cfg;
    cfg.executor = &executor;
    return std::make_unique<taichi::lang::cpu::KernelLauncher>(std::move(cfg));
  } else {
#ifdef TI_WITH_CUDA
    TI_ASSERT(config.arch == taichi::Arch::cuda);
    taichi::lang::cuda::KernelLauncher::Config cfg;
    cfg.executor = &executor;
    return std::make_unique<taichi::lang::cuda::KernelLauncher>(std::move(cfg));
#else
    TI_NOT_IMPLEMENTED;
#endif
  }
}

TiAotModule LlvmRuntime::load_aot_module(const char *module_path) {
  std::unique_ptr<taichi::lang::aot::Module> aot_module{nullptr};
  taichi::lang::LLVM::AotModuleParams aot_params;
  std::string reason;
  aot_params.source = taichi::io::VirtualDir::open(module_path, reason);
  if (!aot_params.source) {
    ti_set_last_error(TI_ERROR_CORRUPTED_DATA, reason.c_str());
    return TI_NULL_HANDLE;
  }
  aot_params.module_path = module_path;
  aot_params.executor_ = executor_;
  aot_params.allocation_result_buffer = result_buffer;
  aot_params.kernel_launcher = make_llvm_aot_launcher(*executor_);

  if (aot_params.source && is_unified_library(*aot_params.source))
    aot_module = load_unified_library(*this, std::move(aot_params.source),
                                      std::move(aot_params.kernel_launcher), nullptr,
                                      executor_, result_buffer);
  else
    aot_module = taichi::lang::LLVM::make_aot_module(std::move(aot_params));
  // The module validates and reserves every tree identity at load time.
  // Kernel dependencies and explicit root views initialize storage on demand.
  return (TiAotModule)(new AotModule(*this, std::move(aot_module)));
}

void LlvmRuntime::buffer_copy(const taichi::lang::DevicePtr &dst,
                              const taichi::lang::DevicePtr &src,
                              size_t size) {
  get().memcpy_internal(dst, src, size);
}

void LlvmRuntime::flush() {
  // (penguinliong) Flush in LLVM backends is a nop atm.
  // TI_NOT_IMPLEMENTED;
}

void LlvmRuntime::wait() {
  wait_impl(true);
}

void LlvmRuntime::wait_for_dense_root() {
  // A borrowed Program can have other users; debug assertion polling also
  // requires completion across domains. Keep both on the full boundary.
  wait_impl(arch != taichi::Arch::cuda || !owned_executor_ || debug_);
}

void LlvmRuntime::wait_impl(bool include_domains) {
  try {
#ifdef TI_WITH_CUDA
    if (arch == taichi::Arch::cuda)
      taichi::lang::CUDAContext::check_runtime_health();
#endif
    // Ordinary prepared replay uses the default stream, outside execution
    // domains. Complete it before Python may release its pending owners.
    if (arch == taichi::Arch::cuda)
      executor_->synchronize();
    if (include_domains)
      synchronize_execution_domains();
    // Device assertion polling launches a query kernel and reads a scalar back
    // even when no assertion fired. It belongs to explicit development mode,
    // not every release transfer/wait. Driver errors and ordering still apply.
    if (debug_)
      check_runtime_error();
  } catch (const taichi::lang::BackendRuntimeError &error) {
    runtime_fault_domain()->report_backend_error(error, 0);
    throw;
  }
}

}  // namespace capi

void ti_set_runtime_debug_mode_ext(TiRuntime runtime, TiBool enabled) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  if (enabled != TI_FALSE && enabled != TI_TRUE) {
    ti_set_last_error(TI_ERROR_INVALID_ARGUMENT, "debug mode requires a boolean");
    return;
  }
  auto &rt = *reinterpret_cast<Runtime *>(runtime);
  std::lock_guard<std::recursive_mutex> lock(rt.submission_mutex());
  if (!taichi::arch_is_cpu(rt.arch) && rt.arch != taichi::Arch::cuda) {
    ti_set_last_error(TI_ERROR_NOT_SUPPORTED, "Device assertion polling requires an LLVM runtime");
    return;
  }
  static_cast<capi::LlvmRuntime &>(rt).set_debug_mode(enabled == TI_TRUE);
  TI_CAPI_TRY_CATCH_END();
}

// function.export_cpu_runtime
void ti_export_cpu_memory(TiRuntime runtime,
                          TiMemory memory,
                          TiCpuMemoryInteropInfo *interop_info) {
  TI_CAPI_TRY_CATCH_BEGIN();
#ifdef TI_WITH_LLVM
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(memory);
  TI_CAPI_ARGUMENT_NULL(interop_info);
  if (((Runtime *)runtime)->arch != taichi::Arch::x64 &&
      ((Runtime *)runtime)->arch != taichi::Arch::arm64) {
    ti_set_last_error(TI_ERROR_INVALID_INTEROP, "arch!= cpu");
    return;
  }

  capi::LlvmRuntime *llvm_runtime =
      static_cast<capi::LlvmRuntime *>((Runtime *)runtime);
  const auto range = llvm_runtime->get_memory(memory);
  if (range.dense_layout)
    throw MemoryBindingError("Raw CPU interop cannot describe a strided ndarray view");

  auto &device = llvm_runtime->get();
  auto &cpu_device = static_cast<taichi::lang::cpu::CpuDevice &>(device);

  auto cpu_info = cpu_device.get_alloc_info(range.allocation);

  interop_info->ptr = static_cast<char *>(cpu_info.ptr) + range.byte_offset;
  interop_info->size = range.size;
#else
  TI_NOT_IMPLEMENTED;
#endif  // TI_WITH_LLVM
  TI_CAPI_TRY_CATCH_END();
}

// function.import_cpu_runtime
TI_DLL_EXPORT TiMemory TI_API_CALL ti_import_cpu_memory(TiRuntime runtime,
                                                        void *ptr,
                                                        size_t memory_size) {
  TiMemory out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
#ifdef TI_WITH_LLVM
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(ptr);
  if (((Runtime *)runtime)->arch != taichi::Arch::x64 &&
      ((Runtime *)runtime)->arch != taichi::Arch::arm64) {
    ti_set_last_error(TI_ERROR_INVALID_INTEROP, "arch!= cpu");
    return TI_NULL_HANDLE;
  }
  capi::LlvmRuntime *llvm_runtime =
      static_cast<capi::LlvmRuntime *>((Runtime *)runtime);

  auto &device = llvm_runtime->get();
  auto &cpu_device = static_cast<taichi::lang::cpu::CpuDevice &>(device);

  taichi::lang::DeviceAllocation device_alloc =
      cpu_device.import_memory(ptr, memory_size);

  // prepare memory object
  out = devalloc2devmem(*llvm_runtime, device_alloc, memory_size, true,
                        reinterpret_cast<uintptr_t>(ptr));
#else
  TI_NOT_IMPLEMENTED;
#endif  // TI_WITH_LLVM
  TI_CAPI_TRY_CATCH_END();
  return out;
}

// function.export_cuda_runtime
void ti_export_cuda_memory(TiRuntime runtime,
                           TiMemory memory,
                           TiCudaMemoryInteropInfo *interop_info) {
  TI_CAPI_TRY_CATCH_BEGIN();
#ifdef TI_WITH_CUDA
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(memory);
  TI_CAPI_ARGUMENT_NULL(interop_info);
  if (((Runtime *)runtime)->arch != taichi::Arch::cuda) {
    ti_set_last_error(TI_ERROR_INVALID_INTEROP, "arch!= cuda");
    return;
  }

  auto *llvm_runtime = static_cast<capi::LlvmRuntime *>((Runtime *)runtime);
  const auto range = llvm_runtime->get_memory(memory);
  if (range.dense_layout)
    throw MemoryBindingError("Raw CUDA interop cannot describe a strided ndarray view");

  auto &device = llvm_runtime->get();
  auto &cuda_device = static_cast<taichi::lang::cuda::CudaDevice &>(device);

  auto cuda_info = cuda_device.get_alloc_info(range.allocation);

  interop_info->ptr = static_cast<char *>(cuda_info.ptr) + range.byte_offset;
  interop_info->size = range.size;
#else
  TI_NOT_IMPLEMENTED;
#endif
  TI_CAPI_TRY_CATCH_END();
}

// function.import_cuda_runtime
TI_DLL_EXPORT TiMemory TI_API_CALL ti_import_cuda_memory(TiRuntime runtime,
                                                         void *ptr,
                                                         size_t memory_size) {
  TiMemory out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
#ifdef TI_WITH_CUDA
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(ptr);
  TI_CAPI_INVALID_INTEROP_ARCH_RV(((Runtime *)runtime)->arch, cuda);
  capi::LlvmRuntime *llvm_runtime =
      static_cast<capi::LlvmRuntime *>((Runtime *)runtime);

  auto &device = llvm_runtime->get();
  auto &cuda_device = static_cast<taichi::lang::cuda::CudaDevice &>(device);

  taichi::lang::DeviceAllocation device_alloc =
      cuda_device.import_memory(ptr, memory_size);

  // prepare memory object
  out = devalloc2devmem(*llvm_runtime, device_alloc, memory_size, true,
                        reinterpret_cast<uintptr_t>(ptr));
#else
  TI_NOT_IMPLEMENTED;
#endif
  TI_CAPI_TRY_CATCH_END();
  return out;
}

// function.set_cuda_stream
TI_DLL_EXPORT void TI_API_CALL ti_set_cuda_stream(void *stream) {
#ifdef TI_WITH_CUDA
  // Ordinary kernels and Graph replay share the legacy default stream.
  // Accepting another stream here would falsely promise interop ordering.
  if (stream != nullptr) {
    ti_set_last_error(TI_ERROR_NOT_SUPPORTED,
                      "CUDA runtime uses the legacy default stream");
  }

#else
  TI_NOT_IMPLEMENTED;
#endif
}

// function.get_cuda_stream
TI_DLL_EXPORT void TI_API_CALL ti_get_cuda_stream(void **stream) {
#ifdef TI_WITH_CUDA
  TI_CAPI_ARGUMENT_NULL(stream);
  *stream = nullptr;
#else
  TI_NOT_IMPLEMENTED;

#endif
}

#endif  // TI_WITH_LLVM
