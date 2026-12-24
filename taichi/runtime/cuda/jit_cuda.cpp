#include "taichi/runtime/cuda/jit_cuda.h"
#include "taichi/runtime/cuda/cuda_artifact_provider.h"
#include "taichi/runtime/cuda/runtime_module.h"
#include "taichi/codegen/llvm/compiled_kernel_data.h"
#include "taichi/runtime/llvm/registration_object.h"
#include "taichi/runtime/llvm/llvm_context.h"
#include "taichi/runtime/llvm/llvm_opt_pipeline.h"
#include "taichi/runtime/llvm/llvm_module_options.h"
#include "taichi/runtime/llvm/aot_snode_relocation.h"
#include "taichi/util/environ_config.h"

#include <cstdlib>
#include <cstdint>

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/Metadata.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "taichi/runtime/llvm/cuda_lowering_target.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/Support/MemoryBuffer.h"

namespace taichi::lang {

#if defined(TI_WITH_CUDA)

void JITModuleCUDA::bind_aot_tree_ids(const std::map<int, int> &bindings) {
  if (bindings.empty())
    return;
  auto &driver = CUDADriver::get_instance();
  TI_ERROR_IF(!driver.module_get_global.available(),
              "CUDA driver does not support PTX AOT resource binding");
  auto context_guard = CUDAContext::get_instance().get_guard();
  for (const auto &[logical, physical] : bindings) {
    const auto symbol = LLVM::aot_tree_id_symbol(logical);
    void *address = nullptr;
    std::size_t size = 0;
    driver.module_get_global(&address, &size, module_, symbol.c_str());
    TI_ERROR_IF(!address || size != sizeof(int32_t) || physical < 0,
                "Invalid CUDA AOT resource relocation {}", symbol);
    int32_t value = physical;
    driver.memcpy_host_to_device(address, &value, sizeof(value));
  }
}

namespace {

constexpr std::size_t kCudaJitLogCapacity = 16 * 1024;

std::string cuda_jit_log_text(const std::vector<char> &buffer) {
  const auto end = std::find(buffer.begin(), buffer.end(), '\0');
  return std::string(buffer.begin(), end);
}

const char *cuda_jit_env(const char *name) {
  const char *value = std::getenv(name);
  return value != nullptr && value[0] != '\0' ? value : "<driver-default>";
}

std::vector<std::string> cuda_kernel_entry_names(llvm::Module &module) {
  std::vector<std::string> entries;
  auto *annotations = module.getNamedMetadata("nvvm.annotations");
  if (annotations == nullptr) {
    return entries;
  }
  for (const auto *node : annotations->operands()) {
    if (node->getNumOperands() < 3) {
      continue;
    }
    const auto *key =
        llvm::dyn_cast_if_present<llvm::MDString>(node->getOperand(1).get());
    const auto *value = llvm::dyn_cast_if_present<llvm::ValueAsMetadata>(
        node->getOperand(0).get());
    if (key == nullptr || key->getString() != "kernel" || value == nullptr) {
      continue;
    }
    const auto *function = llvm::dyn_cast<llvm::Function>(value->getValue());
    if (function != nullptr) {
      entries.push_back(function->getName().str());
    }
  }
  return entries;
}

const char *cuda_artifact_kind_name(CUDAArtifactKind kind) {
  switch (kind) {
    case CUDAArtifactKind::ptx:
      return "ptx";
    case CUDAArtifactKind::cubin:
      return "cubin";
  }
  TI_NOT_IMPLEMENTED
}

const char *cuda_artifact_role_name(JITModuleRole role) {
  switch (role) {
    case JITModuleRole::runtime:
      return "runtime";
    case JITModuleRole::user_kernel:
      return "user_kernel";
  }
  TI_NOT_IMPLEMENTED
}

// Physical group owners are allocated during session initialization. Deferred
// preparation fills existing slots without changing the module-owner vector.
class RuntimeModuleCUDA final : public JITModuleCUDA {
 public:
  using Loader =
      std::function<void(std::unique_ptr<llvm::Module> &, CUDARuntimeGroup)>;

  RuntimeModuleCUDA(const llvm::Module &module,
                    const std::vector<std::string> &entries,
                    const std::map<CUDARuntimeGroup, JITModuleCUDA *> &groups,
                    Loader loader)
      : JITModuleCUDA(nullptr, CUDAArtifactKind::ptx, 0),
        loader_(std::move(loader)) {
    for (const auto &entry : entries)
      entries_.emplace(entry, Entry{cuda_runtime_group(entry), nullptr});
    for (const auto &[group, owner] : groups)
      groups_.emplace(group, Group{owner, false});
    llvm::raw_string_ostream output(bitcode_);
    llvm::WriteBitcodeToFile(module, output);
  }

  void *lookup_function(const std::string &name) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = entries_.find(name);
    TI_ERROR_IF(found == entries_.end(), "Unknown CUDA runtime entry {}", name);
    auto &entry = found->second;
    if (!entry.function) {
      prepare(entry.group);
      entry.function = groups_.at(entry.group).owner->lookup_function(name);
    }
    return entry.function;
  }

  void prepare(CUDARuntimeGroup group) {
    auto &state = groups_.at(group);
    if (state.ready)
      return;
    TI_COMPILE_PROFILER("cuda_runtime_group_prepare")
    auto context_guard = CUDAContext::get_instance().get_guard();
    auto &driver = CUDADriver::get_instance();
    std::uint32_t capture_status = 0;
    driver.stream_get_capture_info_v2(nullptr, &capture_status, nullptr,
                                      nullptr, nullptr, nullptr);
    TI_ERROR_IF(capture_status != 0,
                "Prepare CUDA runtime group {} before stream capture",
                cuda_runtime_group_name(group));
    // Each preparation owns a fresh LLVM context. Failed compilation leaves
    // the immutable bitcode and the empty physical slot available for retry.
    llvm::LLVMContext context;
    auto parsed = llvm::parseBitcodeFile(
        llvm::MemoryBufferRef(bitcode_, "cuda_runtime"), context);
    if (!parsed)
      TI_ERROR("Cannot parse CUDA runtime group: {}",
               llvm::toString(parsed.takeError()));
    auto module = std::move(*parsed);
    retain_cuda_runtime_group(*module, group);
    TI_TRACE("Preparing CUDA runtime group {}", cuda_runtime_group_name(group));
    loader_(module, group);
    state.ready = true;
    if (std::all_of(groups_.begin(), groups_.end(),
                    [](const auto &item) { return item.second.ready; }))
      std::string().swap(bitcode_);
  }

 private:
  struct Entry {
    CUDARuntimeGroup group;
    void *function;
  };
  struct Group {
    JITModuleCUDA *owner;
    bool ready;
  };
  std::mutex mutex_;
  std::string bitcode_;
  std::map<std::string, Entry> entries_;
  std::map<CUDARuntimeGroup, Group> groups_;
  Loader loader_;
};

}  // namespace

std::string convert(std::string new_name);

static std::vector<char> emit_module_to_ptx(
    std::unique_ptr<llvm::Module> &module,
    const CompileConfig &config,
    const CUDACodegenTarget &codegen_target,
    std::vector<int> &tree_relocations);

JITModule *JITSessionCUDA::add_module(std::unique_ptr<llvm::Module> M,
                                      int max_reg,
                                      JITModuleRole role) {
  auto &context = CUDAContext::get_instance();
  const CUDACodegenTarget target{context.get_mcpu(), context.get_mattrs()};
  auto compile = [target, max_reg, role](std::unique_ptr<llvm::Module> &module,
                                         const CompileConfig &config) {
    auto artifact =
        compile_cuda_kernel_artifact(module, config, target, max_reg, role);
    if (config.print_kernel_asm) {
      static FileSequenceWriter writer("taichi_kernel_nvptx_{:04d}.ptx",
                                       "module NVPTX");
      writer.write(std::string(artifact.payload.data(), artifact.code_size()));
    }
    return artifact;
  };
  if (role == JITModuleRole::runtime && cuda_runtime_can_partition(*M) &&
      CUDADriver::get_instance().stream_get_capture_info_v2.available()) {
    const auto entries = cuda_kernel_entry_names(*M);
    std::map<CUDARuntimeGroup, std::unique_ptr<JITModuleCUDA>> owners;
    std::map<CUDARuntimeGroup, JITModuleCUDA *> slots;
    for (const auto &entry : entries) {
      auto group = cuda_runtime_group(entry);
      if (!owners.count(group)) {
        auto owner =
            std::make_unique<JITModuleCUDA>(nullptr, CUDAArtifactKind::ptx, 0);
        slots.emplace(group, owner.get());
        owners.emplace(group, std::move(owner));
      }
    }
    if (owners.count(CUDARuntimeGroup::core) && owners.size() > 1) {
      modules.reserve(modules.size() + owners.size() + 1);
      auto loader = [this, compile, config = config_, slots](
                        std::unique_ptr<llvm::Module> &module,
                        CUDARuntimeGroup group) {
        auto artifact = select_artifact(compile(module, config));
        auto *slot = slots.at(group);
        auto *handle = load_artifact(artifact);
        slot->artifact_kind_ = artifact.kind;
        slot->artifact_code_size_ = artifact.code_size();
        slot->module_ = handle;
      };
      auto proxy = std::make_unique<RuntimeModuleCUDA>(*M, entries, slots,
                                                       std::move(loader));
      // Publish every owner before preparing core. The existing session
      // teardown handles both failed preparation and successfully loaded
      // groups.
      auto *result = proxy.get();
      for (auto &[group, owner] : owners)
        modules.push_back(std::move(owner));
      modules.push_back(std::move(proxy));
      result->prepare(CUDARuntimeGroup::core);
      return result;
    }
  }
  auto artifact = compile(M, config_);
  artifact = select_artifact(std::move(artifact));
  return add_artifact(artifact);
}

JITModule *JITSessionCUDA::add_artifact(const CUDAKernelArtifact &artifact) {
  // Reserve host ownership before loading a driver object, so allocation
  // failure cannot leave an unowned CUDA module behind.
  if (modules.size() == modules.capacity()) {
    modules.reserve(std::max(modules.size() + 1, modules.capacity() * 2));
  }
  auto owned = std::make_unique<JITModuleCUDA>(nullptr, artifact.kind,
                                               artifact.code_size());
  auto *cuda_module = load_artifact(artifact);
  owned->module_ = cuda_module;
  modules.push_back(std::move(owned));
  return modules.back().get();
}

JITSessionCUDA::~JITSessionCUDA() {
  try {
    auto context_guard = CUDAContext::get_instance().get_guard();
    auto context_lock = CUDAContext::get_instance().get_lock_guard();
    for (auto &owned : modules) {
      auto *cuda_module = dynamic_cast<JITModuleCUDA *>(owned.get());
      if (cuda_module == nullptr || cuda_module->module_ == nullptr) {
        continue;
      }
      CUDADriver::get_instance().module_unload(cuda_module->module_);
      cuda::record_cuda_artifact_unload(
          cuda_module->artifact_kind_ == CUDAArtifactKind::cubin,
          cuda_module->artifact_code_size_);
      cuda_module->module_ = nullptr;
    }
  } catch (const std::exception &error) {
    TI_WARN("CUDA JIT session teardown failed: {}", error.what());
  } catch (...) {
    TI_WARN("CUDA JIT session teardown failed");
  }
  modules.clear();
}

CUDAKernelArtifact compile_cuda_kernel_artifact(
    std::unique_ptr<llvm::Module> &module,
    const CompileConfig &config,
    const CUDACodegenTarget &target,
    int max_reg,
    JITModuleRole role) {
  if (const auto lowered = CUDALoweringTarget::read(*module))
    lowered->require_finalization_target(target.mcpu, target.mattrs);
  CUDAKernelArtifact artifact;
  artifact.kind = CUDAArtifactKind::ptx;
  artifact.role = role;

  // Canonicalize names before capturing the entry manifest. LLVM's optimizer
  // may discard metadata nodes after code generation, so the manifest cannot
  // be reconstructed reliably from the emitted module.
  for (auto &global : module->globals()) {
    global.setName(convert(global.getName().str()));
  }
  for (auto &function : *module) {
    function.setName(convert(function.getName().str()));
  }
  artifact.entry_names = cuda_kernel_entry_names(*module);
  const auto options = LLVMModuleOptions::read(*module, config);
  // Reuse only LLVM's output. Keep target checks, symbol discovery, provider
  // selection, driver loading and launch bindings local to this registration.
  const auto *compiled = LLVM::RegistrationObject::lookup(module.get());
  auto ptx = compiled ? compiled->registration_code() : nullptr;
  if (ptx) {
    TI_COMPILE_PROFILER("cpp.unified.cuda.restore_ptx");
    artifact.payload.assign(ptx->begin(), ptx->end());
  } else {
    artifact.payload =
        emit_module_to_ptx(module, config, target, artifact.aot_tree_relocations);
    if (compiled && artifact.aot_tree_relocations.empty()) {
      TI_COMPILE_PROFILER("cpp.unified.cuda.capture_ptx");
      compiled->set_registration_code(
          std::string(artifact.payload.begin(), artifact.payload.end()));
    }
  }
  artifact.target_identity = target.identity();
  artifact.provider_identity = "llvm_nvptx";
  artifact.max_registers = max_reg;
  artifact.fast_math = options.fast_math;
  artifact.llvm_opt_level = options.opt_level;
  return artifact;
}

CUDAKernelArtifact JITSessionCUDA::select_artifact(
    CUDAKernelArtifact artifact) {
  const auto configuration_identity =
      cuda::cuda_artifact_provider_configuration_identity();
  if (!artifact_provider_configuration_identity_) {
    artifact_provider_configuration_identity_ = configuration_identity;
  } else {
    TI_ERROR_IF(
        *artifact_provider_configuration_identity_ != configuration_identity,
        "CUDA artifact provider environment changed after JIT "
        "session initialization. Set provider options before "
        "ti.init() and keep them stable until ti.reset().");
  }
  return cuda::select_cuda_kernel_artifact(std::move(artifact), config_);
}

void *JITSessionCUDA::load_artifact(const CUDAKernelArtifact &artifact) {
  auto context_guard = CUDAContext::get_instance().get_guard();
  // Create module for object
  void *cuda_module = nullptr;
  TI_TRACE("CUDA {} artifact size: {:.2f}KB",
           cuda_artifact_kind_name(artifact.kind),
           artifact.code_size() / 1024.0);
  auto t = Time::get_time();
  TI_TRACE(
      "Loading CUDA artifact: kind={}, role={}, provider={}, target={}, entries={}",
      cuda_artifact_kind_name(artifact.kind),
      cuda_artifact_role_name(artifact.role), artifact.provider_identity,
      artifact.target_identity, artifact.entry_names.size());
  [[maybe_unused]] auto _ = CUDAContext::get_instance().get_lock_guard();

  constexpr int max_num_options = 8;
  int num_options = 0;
  uint32 options[max_num_options];
  void *option_values[max_num_options];
  int max_registers = artifact.max_registers;

  auto &driver = CUDADriver::get_instance();
  const bool jit_diagnostics =
      get_environ_config("TI_CUDA_JIT_DIAGNOSTICS", 0) != 0 &&
      driver.nvidia_extensions_available();
  float driver_wall_time_ms = 0.0f;
  std::vector<char> info_log;
  std::vector<char> error_log;
  if (jit_diagnostics) {
    info_log.resize(kCudaJitLogCapacity);
    error_log.resize(kCudaJitLogCapacity);
  }
  uint32 info_log_capacity = static_cast<uint32>(info_log.size());
  uint32 error_log_capacity = static_cast<uint32>(error_log.size());

  // Insert options
  if (artifact.kind == CUDAArtifactKind::ptx && max_registers != 0) {
    options[num_options] = CU_JIT_MAX_REGISTERS;
    // Integer options are encoded in the pointer slot itself. Only buffer
    // options and CU_JIT_WALL_TIME take addresses of host storage.
    option_values[num_options] =
        reinterpret_cast<void *>(static_cast<std::uintptr_t>(max_registers));
    num_options++;
  }

  if (jit_diagnostics) {
    options[num_options] = CU_JIT_WALL_TIME;
    option_values[num_options] = &driver_wall_time_ms;
    num_options++;
    options[num_options] = CU_JIT_INFO_LOG_BUFFER;
    option_values[num_options] = info_log.data();
    num_options++;
    options[num_options] = CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES;
    option_values[num_options] =
        reinterpret_cast<void *>(static_cast<std::uintptr_t>(info_log_capacity));
    num_options++;
    options[num_options] = CU_JIT_ERROR_LOG_BUFFER;
    option_values[num_options] = error_log.data();
    num_options++;
    options[num_options] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
    option_values[num_options] =
        reinterpret_cast<void *>(static_cast<std::uintptr_t>(error_log_capacity));
    num_options++;
  }

  TI_ASSERT(num_options <= max_num_options);

  bool load_succeeded = false;
  try {
    TI_COMPILE_PROFILER("cuda_driver_module_load")
    driver.module_load_data_ex(&cuda_module,
                               reinterpret_cast<const char *>(artifact.data()),
                               num_options, options, option_values);
    load_succeeded = true;
  } catch (...) {
    const auto host_wall_ms = (Time::get_time() - t) * 1000.0;
    const auto info = cuda_jit_log_text(info_log);
    const auto error = cuda_jit_log_text(error_log);
    driver.record_jit_module_load(
        artifact.kind == CUDAArtifactKind::ptx ? artifact.code_size() : 0,
        static_cast<uint64_t>(host_wall_ms * 1000000.0),
        static_cast<uint64_t>(driver_wall_time_ms * 1000.0f), jit_diagnostics,
        info.size(), error.size());
    if (jit_diagnostics) {
      TI_WARN(
          "CUDA artifact load failed: kind={}, provider={}, target={}, "
          "host_wall_ms={}, driver_wall_ms={}, info='{}', error='{}'",
          cuda_artifact_kind_name(artifact.kind), artifact.provider_identity,
          artifact.target_identity, host_wall_ms, driver_wall_time_ms, info,
          error.empty() ? "CUDA driver returned no error log" : error);
    } else if (get_environ_config("TI_CUDA_JIT_DIAGNOSTICS", 0) != 0) {
      TI_WARN("CUDA artifact load failed: kind={}, target={}. "
              "JIT diagnostics unavailable on this driver.",
              cuda_artifact_kind_name(artifact.kind), artifact.target_identity);
    } else {
      TI_WARN("CUDA artifact load failed: kind={}, target={}. "
              "Set TI_CUDA_JIT_DIAGNOSTICS=1 before retrying for the driver log.",
              cuda_artifact_kind_name(artifact.kind), artifact.target_identity);
    }
    throw;
  }

  const auto host_wall_ms = (Time::get_time() - t) * 1000.0;
  const auto info = cuda_jit_log_text(info_log);
  const auto error = cuda_jit_log_text(error_log);
  driver.record_jit_module_load(
      artifact.kind == CUDAArtifactKind::ptx ? artifact.code_size() : 0,
      static_cast<uint64_t>(host_wall_ms * 1000000.0),
      static_cast<uint64_t>(driver_wall_time_ms * 1000.0f), jit_diagnostics,
      info.size(), error.size());
  cuda::record_cuda_artifact_load(artifact.entry_names.size(),
                                  artifact.kind == CUDAArtifactKind::cubin,
                                  artifact.code_size());
  TI_TRACE("CUDA module load time : {}ms", host_wall_ms);
  if (jit_diagnostics && load_succeeded) {
    TI_INFO(
        "CUDA JIT diagnostics: route=driver_{}, provider={}, target={}, "
        "entries={}, code_bytes={}, "
        "host_wall_ms={}, driver_wall_ms={}, CUDA_CACHE_DISABLE={}, "
        "CUDA_CACHE_PATH={}, CUDA_CACHE_MAXSIZE={}, "
        "CUDA_FORCE_PTX_JIT={}, info='{}', error='{}'",
        cuda_artifact_kind_name(artifact.kind), artifact.provider_identity,
        artifact.target_identity, artifact.entry_names.size(),
        artifact.code_size(), host_wall_ms, driver_wall_time_ms,
        cuda_jit_env("CUDA_CACHE_DISABLE"), cuda_jit_env("CUDA_CACHE_PATH"),
        cuda_jit_env("CUDA_CACHE_MAXSIZE"), cuda_jit_env("CUDA_FORCE_PTX_JIT"),
        info, error);
  }
  return cuda_module;
}

bool JITSessionCUDA::remove_module(JITModule *module) {
  auto module_it =
      std::find_if(modules.begin(), modules.end(),
                   [module](const std::unique_ptr<JITModule> &owned) {
                     return owned.get() == module;
                   });
  if (module_it == modules.end()) {
    return false;
  }
  auto *cuda_module = dynamic_cast<JITModuleCUDA *>(module_it->get());
  TI_ASSERT(cuda_module != nullptr);
  auto context_guard = CUDAContext::get_instance().get_guard();
  auto context_lock = CUDAContext::get_instance().get_lock_guard();
  CUDADriver::get_instance().module_unload(cuda_module->module_);
  cuda::record_cuda_artifact_unload(
      cuda_module->artifact_kind_ == CUDAArtifactKind::cubin,
      cuda_module->artifact_code_size_);
  cuda_module->module_ = nullptr;
  modules.erase(module_it);
  return true;
}

std::string cuda_mattrs() {
  return CUDAContext::get_instance().get_mattrs();
}

std::string convert(std::string new_name) {
  // Evil C++ mangling on Windows will lead to "unsupported characters in
  // symbol" error in LLVM PTX printer. Convert here.
  for (int i = 0; i < (int)new_name.size(); i++) {
    if (new_name[i] == '@') {
      new_name.replace(i, 1, "_at_");
    } else if (new_name[i] == '?') {
      new_name.replace(i, 1, "_qm_");
    } else if (new_name[i] == '$') {
      new_name.replace(i, 1, "_dl_");
    } else if (new_name[i] == '<') {
      new_name.replace(i, 1, "_lb_");
    } else if (new_name[i] == '>') {
      new_name.replace(i, 1, "_rb_");
    } else if (!std::isalpha(new_name[i]) && !std::isdigit(new_name[i]) &&
               new_name[i] != '_' && new_name[i] != '.') {
      new_name.replace(i, 1, "_xx_");
    }
  }
  if (!new_name.empty())
    TI_ASSERT(isalpha(new_name[0]) || new_name[0] == '_' || new_name[0] == '.');
  return new_name;
}

static std::vector<char> emit_module_to_ptx(
    std::unique_ptr<llvm::Module> &module,
    const CompileConfig &config,
    const CUDACodegenTarget &codegen_target,
    std::vector<int> &tree_relocations) {
  TI_AUTO_PROF
  const auto module_options = LLVMModuleOptions::read(*module, config);
  // Part of this function is borrowed from Halide::CodeGen_PTX_Dev.cpp
  if (llvm::verifyModule(*module, &llvm::errs())) {
    module->print(llvm::errs(), nullptr);
    TI_ERROR("LLVM Module broken");
  }

  using namespace llvm;

  if (config.print_kernel_llvm_ir) {
    static FileSequenceWriter writer("taichi_kernel_cuda_llvm_ir_{:04d}.ll",
                                     "unoptimized LLVM IR (CUDA)");
    writer.write(module.get());
  }

  llvm::Triple triple(module->getTargetTriple());
  TI_ERROR_IF(triple.getArch() != llvm::Triple::nvptx64,
              "CUDA artifact requires an nvptx64 module target");

  // Allocate target machine

  std::string err_str;
  const llvm::Target *target =
      TargetRegistry::lookupTarget(triple.str(), err_str);
  TI_ERROR_UNLESS(target, err_str);

  // Query LLVM's compiled-in table rather than accepting an unknown CPU or
  // feature that LLVM would otherwise diagnose and ignore. No GPU is queried.
  std::unique_ptr<llvm::MCSubtargetInfo> target_info(
      target->createMCSubtargetInfo(triple.str(), "", ""));
  TI_ERROR_IF(!target_info || codegen_target.mcpu.empty() ||
                  !target_info->isCPUStringValid(codegen_target.mcpu),
              "Unsupported CUDA code-generation target {}",
              codegen_target.mcpu);
  llvm::SmallVector<llvm::StringRef, 8> features;
  llvm::StringRef(codegen_target.mattrs).split(features, ',', -1, false);
  for (auto feature : features) {
    TI_ERROR_IF(feature.size() < 2 ||
                    (feature.front() != '+' && feature.front() != '-'),
                "CUDA target feature must have an explicit sign: {}",
                feature.str());
    bool known = false;
    for (const auto &supported : target_info->getAllProcessorFeatures()) {
      if (feature.drop_front() == supported.Key) {
        known = true;
        break;
      }
    }
    TI_ERROR_IF(!known, "Unsupported CUDA target feature {}", feature.str());
  }
  // A cached/module-level target must not override the frozen export target.
  for (auto &function : *module) {
    function.addFnAttr("target-cpu", codegen_target.mcpu);
    function.addFnAttr("target-features", codegen_target.mattrs);
  }

  TargetOptions options;
  if (module_options.fast_math) {
    options.AllowFPOpFusion = FPOpFusion::Fast;
    // See NVPTXISelLowering.cpp
    // Setting UnsafeFPMath true will result in approximations such as
    // sqrt.approx in PTX for both f32 and f64
    options.UnsafeFPMath = 1;
    options.NoInfsFPMath = 1;
    options.NoNaNsFPMath = 1;
  } else {
    options.AllowFPOpFusion = FPOpFusion::Strict;
    options.UnsafeFPMath = 0;
    options.NoInfsFPMath = 0;
    options.NoNaNsFPMath = 0;
  }
  options.HonorSignDependentRoundingFPMathOption = 0;
  options.NoZerosInBSS = 0;
  options.GuaranteedTailCallOpt = 0;

  std::unique_ptr<TargetMachine> target_machine(target->createTargetMachine(
      triple.str(), codegen_target.mcpu, codegen_target.mattrs,
      options, llvm::Reloc::PIC_, llvm::CodeModel::Small,
      llvm::CodeGenOptLevel::Aggressive));

  TI_ERROR_UNLESS(target_machine.get(), "Could not allocate target machine!");

  module->setDataLayout(target_machine->createDataLayout());

  // Set up passes
  llvm::SmallString<8> outstr;
  raw_svector_ostream ostream(outstr);
  ostream.SetUnbuffered();

  // NVidia's libdevice library uses a __nvvm_reflect to choose
  // how to handle denormalized numbers. (The pass replaces calls
  // to __nvvm_reflect with a constant via a map lookup. The inliner
  // pass then resolves these situations to fast code, often a single
  // instruction per decision point.)
  //
  // The default is (more) IEEE like handling. FTZ mode flushes them
  // to zero. (This may only apply to single-precision.)
  //
  // The libdevice documentation covers other options for math accuracy
  // such as replacing division with multiply by the reciprocal and
  // use of fused-multiply-add, but they do not seem to be controlled
  // by this __nvvvm_reflect mechanism and may be flags to earlier compiler
  // passes.
  const auto kFTZDenorms = 1;

  // Insert a module flag for the FTZ handling.
  module->addModuleFlag(llvm::Module::Override, "nvvm-reflect-ftz",
                        kFTZDenorms);

  if (kFTZDenorms) {
    for (llvm::Function &fn : *module) {
      /* nvptx-f32ftz was deprecated.
       *
       * https://github.com/llvm/llvm-project/commit/a4451d88ee456304c26d552749aea6a7f5154bde#diff-6fda74ef428299644e9f49a2b0994c0d850a760b89828f655030a114060d075a
       */
      fn.addFnAttr("denormal-fp-math-f32", "preserve-sign");

      // Use unsafe fp math for sqrt.approx instead of sqrt.rn
      fn.addFnAttr("unsafe-fp-math", "true");
    }
  }

  // Run the standard O3 optimization pipeline via the New PassManager.
  // NVPTX does not use the generic LoopVectorize / SLPVectorize passes,
  // so we leave them disabled — matching the original PassManagerBuilder
  // configuration (`b.LoopVectorize = false; b.SLPVectorize = false;`).
  {
    TI_PROFILER("llvm_module_opt_pipeline");
    LLVMOptPipelineOptions opts;
    opts.opt_level = llvm_opt_level_from_int(module_options.opt_level);
    opts.loop_vectorize = false;
    opts.slp_vectorize = false;
    opts.run_post_gep_passes = true;
    run_module_opt_pipeline(*module, target_machine.get(), opts);
  }

  // NVPTX can still contract a plain fmul into an adjacent add or sub
  // despite FPOpFusion::Strict. Pin the product's rounding after LLVM
  // optimization, preserving explicit fma and the existing f32 FTZ mode.
  if (!module_options.fast_math) {
    for (auto &fn : *module) {
      for (auto &block : fn) {
        for (auto it = block.begin(); it != block.end();) {
          auto &op = *it++;
          if (op.getOpcode() != Instruction::FMul ||
              (!op.getType()->isFloatTy() && !op.getType()->isDoubleTy()))
            continue;
          auto id = op.getType()->isFloatTy() ? Intrinsic::nvvm_mul_rn_ftz_f
                                             : Intrinsic::nvvm_mul_rn_d;
          IRBuilder<> builder(&op);
          auto *rounded = builder.CreateIntrinsic(id, {}, {op.getOperand(0), op.getOperand(1)});
          op.replaceAllUsesWith(rounded);
          op.eraseFromParent();
        }
      }
    }
  }

  // Inlining can remove StructMeta and leave externally visible relocation
  // constants with no users. Do not emit or bind those dead resources.
  tree_relocations = LLVM::prepare_ptx_tree_relocations(*module);

  // Emit PTX via the Legacy PassManager — `addPassesToEmitFile` still
  // requires it in LLVM 19/20+ (codegen has not yet been ported).
  target_machine->Options.MCOptions.AsmVerbose = true;

  legacy::PassManager emit_pm;
  bool fail = target_machine->addPassesToEmitFile(
      emit_pm, ostream, nullptr, llvm::CodeGenFileType::AssemblyFile, true);

  TI_ERROR_IF(fail, "Failed to set up passes to emit PTX source\n");

  {
    TI_PROFILER("llvm_emit_ptx");
    emit_pm.run(*module);
  }

  if (config.print_kernel_llvm_ir_optimized) {
    static FileSequenceWriter writer(
        "taichi_kernel_cuda_llvm_ir_optimized_{:04d}.ll",
        "optimized LLVM IR (CUDA)");
    writer.write(module.get());
  }

  std::vector<char> buffer(outstr.begin(), outstr.end());

  // Null-terminate the ptx source
  buffer.push_back(0);
  return buffer;
}

std::unique_ptr<JITSession> create_llvm_jit_session_cuda(
    TaichiLLVMContext *tlctx,
    const CompileConfig &config,
    Arch arch) {
  TI_ASSERT(arch == Arch::cuda);
  // https://docs.nvidia.com/cuda/nvvm-ir-spec/index.html#data-layout
  auto data_layout = TaichiLLVMContext::get_data_layout(arch);
  return std::make_unique<JITSessionCUDA>(tlctx, config, data_layout);
}
#else
std::unique_ptr<JITSession> create_llvm_jit_session_cuda(
    TaichiLLVMContext *tlctx,
    const CompileConfig &config,
    Arch arch) {
  TI_NOT_IMPLEMENTED
}
#endif

}  // namespace taichi::lang
