#include "gtest/gtest.h"

#include <fstream>

#include "taichi/common/platform_macros.h"
#include "taichi/common/cleanup.h"
#include "taichi/common/filesystem.hpp"

#ifdef TI_WITH_LLVM
#if defined(TI_PLATFORM_LINUX) || defined(TI_PLATFORM_WINDOWS)

namespace fs = std::filesystem;

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include "taichi/rhi/arch.h"
#include "taichi/runtime/llvm/llvm_context.h"
#include "taichi/runtime/llvm/llvm_offline_cache.h"
#include "taichi/runtime/llvm/aot_artifact_integrity.h"
#include "taichi/runtime/program_impls/llvm/llvm_program.h"
#include "taichi/program/compile_config.h"
#include "taichi/program/program.h"

namespace taichi::lang {
namespace {

static llvm::Triple get_host_target_triple() {
  auto expected_jtmb = llvm::orc::JITTargetMachineBuilder::detectHost();
  if (!expected_jtmb) {
    TI_ERROR("LLVM TargetMachineBuilder has failed.");
  }
  return expected_jtmb->getTargetTriple();
}

static std::unique_ptr<llvm::TargetMachine> get_host_target_machine() {
  auto triple = get_host_target_triple();

  std::string err_str;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(triple.str(), err_str);
  TI_ERROR_UNLESS(target, err_str);

  llvm::TargetOptions options;
  options.AllowFPOpFusion = llvm::FPOpFusion::Fast;
  options.UnsafeFPMath = 1;
  options.NoInfsFPMath = 1;
  options.NoNaNsFPMath = 1;
  options.HonorSignDependentRoundingFPMathOption = false;
  options.NoZerosInBSS = false;
  options.GuaranteedTailCallOpt = false;

  llvm::StringRef mcpu = llvm::sys::getHostCPUName();
  std::unique_ptr<llvm::TargetMachine> target_machine(
      target->createTargetMachine(triple.str(), mcpu.str(), "", options,
                                  llvm::Reloc::PIC_, llvm::CodeModel::Small,
                                  llvm::CodeGenOptLevel::Aggressive));
  return target_machine;
}

constexpr char kKernelName[] = "foo";
constexpr char kTaskName[] = "my_add";
constexpr int kBlockDim = 1;
constexpr int kGridDim = 1;

using Format = LlvmOfflineCache::Format;

class ObservedDirectory : public io::VirtualDir {
 public:
  explicit ObservedDirectory(const std::string &path)
      : files(io::VirtualDir::from_fs_dir(path)) {
  }
  bool get_file_size(const std::string &path, size_t &size) const override {
    return files->get_file_size(path, size);
  }
  size_t load_file(const std::string &path,
                   void *data,
                   size_t size) const override {
    ++reads[path];
    return files->load_file(path, data, size);
  }
  std::unique_ptr<io::VirtualDir> files;
  mutable std::unordered_map<std::string, int> reads;
};

class LlvmOfflineCacheTest : public testing::TestWithParam<Format> {
 protected:
  void SetUp() override {
    const auto arch = host_arch();
    config_.print_kernel_llvm_ir = false;
    prog_ = std::make_unique<Program>(arch);
    auto *llvm_prog_ = get_llvm_program(prog_.get());
    tlctx_ = llvm_prog_->get_llvm_context();
    executor_ = llvm_prog_->get_runtime_executor();
  }

  static std::unique_ptr<llvm::Module> make_module(
      llvm::LLVMContext &llvm_ctx) {
    auto target_machine = get_host_target_machine();

    auto mod = std::make_unique<llvm::Module>("my_mod", llvm_ctx);
    auto builder = std::make_unique<llvm::IRBuilder<>>(llvm_ctx);
    auto *const int32_ty = llvm::Type::getInt32Ty(llvm_ctx);
    auto *const func_ty =
        llvm::FunctionType::get(int32_ty, {int32_ty, int32_ty},
                                /*isVarArg=*/false);
    auto *const func = llvm::Function::Create(
        func_ty, llvm::Function::ExternalLinkage, kTaskName, mod.get());
    std::vector<llvm::Value *> args;
    for (auto &a : func->args()) {
      args.push_back(&a);
    }
    auto *entry_block = llvm::BasicBlock::Create(llvm_ctx, "entry", func);
    builder->SetInsertPoint(entry_block);
    auto *ret_val = builder->CreateAdd(args[0], args[1], "add");
    builder->CreateRet(ret_val);

    mod->setDataLayout(target_machine->createDataLayout());

    llvm::verifyFunction(*func);
    return mod;
  }

  CompileConfig config_;
  // Program is *absolutely unnecessary* in this test. However, it is by far the
  // easiest approach in Taichi to use LLVM infra (e.g. JIT session).
  std::unique_ptr<Program> prog_{nullptr};
  TaichiLLVMContext *tlctx_{nullptr};
  LlvmRuntimeExecutor *executor_{nullptr};
};

TEST_P(LlvmOfflineCacheTest, ReadWrite) {
  const auto llvm_fmt = GetParam();
  fs::path tmp_dir{fs::temp_directory_path() /= std::tmpnam(nullptr)};
  auto cleanup = make_cleanup([tmp_dir]() { fs::remove_all(tmp_dir); });
  const auto tmp_dir_str{tmp_dir.u8string()};
  const bool dir_ok = fs::create_directories(tmp_dir);
  ASSERT_TRUE(dir_ok);
  const std::vector<std::pair<std::vector<int>, Callable::Parameter>>
      arg_infos = {
          {{0}, Callable::Parameter{DataType(PrimitiveType::i32), false}},
          {{1}, Callable::Parameter{DataType(PrimitiveType::i32), false}},
      };
  auto member1 = AbstractDictionaryMember{PrimitiveType::i32, "a"};
  auto member2 = AbstractDictionaryMember{PrimitiveType::i32, "b"};
  auto struct_type =
      TypeFactory::get_instance().get_struct_type({member1, member2});
  auto arg_type = tlctx_->get_struct_type_with_data_layout(
      struct_type->as<StructType>(), tlctx_->get_data_layout_string());
  {
    auto llvm_ctx = std::make_unique<llvm::LLVMContext>();

    // Opaque pointers are mandatory on LLVM 15+ in the configurations
    // Taichi now supports; the previous `setOpaquePointers(false)` call
    // was removed in LLVM 19. The offline-cache bitcode this test emits
    // is round-tripped through the same context, so the mode is
    // self-consistent without the explicit toggle.
    LlvmOfflineCache::KernelCacheData kcache;
    kcache.created_at = 1;
    kcache.last_used_at = 1;
    kcache.kernel_key = kKernelName;
    std::vector<OffloadedTask> tasks;
    OffloadedTask task;
    task.name = kTaskName;
    task.block_dim = kBlockDim;
    task.grid_dim = kGridDim;
    tasks.push_back(task);
    kcache.compiled_data.tasks = tasks;
    kcache.compiled_data.module = make_module(*llvm_ctx);
    kcache.args = arg_infos;
    kcache.args_type = arg_type.first;
    kcache.args_size = arg_type.second;
    LlvmOfflineCacheFileWriter writer1;
    writer1.add_kernel_cache(kKernelName, kcache.clone());
    writer1.set_no_mangle();
    writer1.dump(tmp_dir_str, llvm_fmt, /*merge_with_old=*/false);
    // Dump twice to verify the correctness of LlvmOfflineCacheFileWriter::dump
    LlvmOfflineCacheFileWriter writer2;
    writer2.add_kernel_cache(kKernelName, kcache.clone());
    writer2.set_no_mangle();
    writer2.dump(tmp_dir_str, llvm_fmt, /*merge_with_old=*/false);
  }

  auto *llvm_ctx = tlctx_->get_this_thread_context();
  auto reader = LlvmOfflineCacheFileReader::make(tmp_dir_str, llvm_fmt);
  {
    LlvmOfflineCache::KernelCacheData kcache;
    const bool ok = reader->get_kernel_cache(kcache, kKernelName, *llvm_ctx);
    ASSERT_TRUE(ok);
    EXPECT_EQ(kcache.kernel_key, kKernelName);
    EXPECT_EQ(kcache.compiled_data.tasks.size(), 1);
    const auto &task0 = kcache.compiled_data.tasks.front();
    EXPECT_EQ(task0.name, kTaskName);

    ASSERT_NE(kcache.compiled_data.module, nullptr);
    auto jit_module =
        executor_->create_jit_module(std::move(kcache.compiled_data.module));
    using FuncType = int (*)(int, int);
    FuncType my_add = (FuncType)jit_module->lookup_function(kTaskName);
    const auto res = my_add(40, 2);
    EXPECT_EQ(res, 42);
  };
  {
    // Do it twice. No file IO this time.
    LlvmOfflineCache::KernelCacheData kcache;
    const bool ok = reader->get_kernel_cache(kcache, kKernelName, *llvm_ctx);
    ASSERT_TRUE(ok);
    const auto &actual_arg_infos = kcache.args;
    EXPECT_EQ(actual_arg_infos, arg_infos);
  };
  {
    LlvmOfflineCache::KernelCacheData owned;
    ASSERT_TRUE(reader->take_kernel_cache(owned, kKernelName, *llvm_ctx));
    ASSERT_NE(owned.compiled_data.module, nullptr);
    EXPECT_EQ(owned.args, arg_infos);
    EXPECT_FALSE(reader->has_kernel(kKernelName));
    EXPECT_FALSE(reader->take_kernel_cache(owned, kKernelName, *llvm_ctx));
    reader.reset();
    EXPECT_NE(owned.compiled_data.module->getFunction(kTaskName), nullptr);
  }

  // Archive readers share this interface. Opening retains the source and reads
  // only metadata; executable payloads stay lazy and are consumed once.
  auto directory = std::make_shared<ObservedDirectory>(tmp_dir_str);
  std::vector<char> metadata;
  ASSERT_TRUE(directory->files->load_file("metadata.tcb", metadata));
  const auto checksum = LLVM::aot_artifact_sha256(
      llvm::StringRef(metadata.data(), metadata.size()));
  reader = LlvmOfflineCacheFileReader::make(directory, llvm_fmt, checksum);
  ASSERT_NE(reader, nullptr);
  EXPECT_EQ(directory->reads.size(), 1);
  EXPECT_EQ(directory->reads["metadata.tcb"], 1);
  std::weak_ptr<ObservedDirectory> lifetime = directory;
  directory.reset();
  LlvmOfflineCache::KernelCacheData from_directory;
  ASSERT_TRUE(
      reader->take_kernel_cache(from_directory, kKernelName, *llvm_ctx));
  ASSERT_NE(from_directory.compiled_data.module, nullptr);
  EXPECT_EQ(from_directory.args, arg_infos);
  EXPECT_EQ(lifetime.lock()->reads.size(), 2);
  EXPECT_EQ(lifetime.lock()->reads[std::string(kKernelName) +
                                   (llvm_fmt == Format::LL ? ".ll" : ".bc")],
            1);
  reader.reset();
  EXPECT_TRUE(lifetime.expired());

  // Specializations reload private IR while sharing one verified catalog.
  // Mutating one returned module/contract cannot contaminate the next load.
  directory = std::make_shared<ObservedDirectory>(tmp_dir_str);
  reader = LlvmOfflineCacheFileReader::make(directory, llvm_fmt, checksum);
  LlvmOfflineCache::KernelCacheData first, second;
  ASSERT_TRUE(reader->take_kernel_cache(first, kKernelName, *llvm_ctx, true));
  ASSERT_NE(reader->kernel_metadata(kKernelName), nullptr);
  EXPECT_EQ(reader->kernel_metadata(kKernelName)->compiled_data.module, nullptr);
  first.compiled_data.module->getFunction(kTaskName)->setName("private_copy");
  first.compiled_data.tasks.front().name = "private_copy";
  ASSERT_TRUE(reader->take_kernel_cache(second, kKernelName, *llvm_ctx, true));
  EXPECT_NE(second.compiled_data.module->getFunction(kTaskName), nullptr);
  EXPECT_EQ(second.compiled_data.module->getFunction("private_copy"), nullptr);
  EXPECT_EQ(second.compiled_data.tasks.front().name, kTaskName);
  EXPECT_EQ(reader->kernel_metadata(kKernelName)->compiled_data.module, nullptr);
  EXPECT_EQ(directory->reads["metadata.tcb"], 1);
  EXPECT_EQ(directory->reads[std::string(kKernelName) +
                                (llvm_fmt == Format::LL ? ".ll" : ".bc")], 2);
  EXPECT_ANY_THROW(LlvmOfflineCacheFileReader::make(directory, llvm_fmt,
                                                   std::string(64, '0')));
}

TEST_P(LlvmOfflineCacheTest, ConsumeFailureLeavesArtifactFilesUntouched) {
  const auto format = GetParam();
  fs::path path{fs::temp_directory_path() /= std::tmpnam(nullptr)};
  auto cleanup = make_cleanup([path]() { fs::remove_all(path); });
  ASSERT_TRUE(fs::create_directories(path));
  auto *ctx = tlctx_->get_this_thread_context();
  LlvmOfflineCache::KernelCacheData cache;
  cache.kernel_key = kKernelName;
  cache.created_at = 1;
  cache.last_used_at = 1;
  cache.compiled_data.module = make_module(*ctx);
  cache.compiled_data.tasks.emplace_back("missing_function", 1, 1);
  LlvmOfflineCacheFileWriter writer;
  writer.add_kernel_cache(kKernelName, std::move(cache));
  writer.set_no_mangle();
  writer.dump(path.u8string(), format, false);
  const auto payload = path / (std::string(kKernelName) + (format == Format::LL ? ".ll" : ".bc"));
  ASSERT_TRUE(fs::exists(payload));
  const auto size = fs::file_size(payload);
  auto reader = LlvmOfflineCacheFileReader::make(path.u8string(), format);
  ASSERT_NE(reader, nullptr);
  LlvmOfflineCache::KernelCacheData result;
  EXPECT_FALSE(reader->take_kernel_cache(result, kKernelName, *ctx));
  EXPECT_TRUE(reader->has_kernel(kKernelName));
  EXPECT_EQ(reader->kernel_failure_reason(kKernelName),
            "Missing LLVM task definition: missing_function");
  EXPECT_FALSE(reader->take_kernel_cache(result, kKernelName, *ctx));
  EXPECT_EQ(result.compiled_data.module, nullptr);
  EXPECT_TRUE(fs::exists(payload));
  EXPECT_EQ(fs::file_size(payload), size);
}

TEST_P(LlvmOfflineCacheTest, SelectedFormatDoesNotFallBack) {
  fs::path path{fs::temp_directory_path() /= std::tmpnam(nullptr)};
  auto cleanup = make_cleanup([path]() { fs::remove_all(path); });
  ASSERT_TRUE(fs::create_directories(path));
  auto *ctx = tlctx_->get_this_thread_context();
  LlvmOfflineCache::KernelCacheData cache;
  cache.kernel_key = kKernelName;
  cache.created_at = cache.last_used_at = 1;
  cache.compiled_data.module = make_module(*ctx);
  cache.compiled_data.tasks.emplace_back(kTaskName, 1, 1);
  LlvmOfflineCacheFileWriter writer;
  writer.add_kernel_cache(kKernelName, std::move(cache));
  writer.set_no_mangle();
  writer.dump(path.u8string(), static_cast<Format>(Format::LL | Format::BC));

  const auto selected = path / (std::string(kKernelName) +
                               (GetParam() == Format::LL ? ".ll" : ".bc"));
  {
    std::ofstream out(selected, std::ios::binary | std::ios::trunc);
    out << "corrupt selected representation";
  }
  auto reader = LlvmOfflineCacheFileReader::make(path.u8string(), GetParam());
  ASSERT_NE(reader, nullptr);
  LlvmOfflineCache::KernelCacheData result;
  EXPECT_FALSE(reader->take_kernel_cache(result, kKernelName, *ctx));
  EXPECT_FALSE(reader->take_kernel_cache(result, kKernelName, *ctx));
  EXPECT_NE(reader->kernel_failure_reason(kKernelName)
                .find("Cannot decode " + selected.filename().string()),
            std::string::npos);
  EXPECT_TRUE(fs::exists(selected));
  EXPECT_EQ(result.compiled_data.module, nullptr);

  fs::remove(selected);
  reader = LlvmOfflineCacheFileReader::make(path.u8string(), GetParam());
  ASSERT_NE(reader, nullptr);
  EXPECT_FALSE(reader->take_kernel_cache(result, kKernelName, *ctx));
  const auto other = GetParam() == Format::LL ? Format::BC : Format::LL;
  reader = LlvmOfflineCacheFileReader::make(path.u8string(), other);
  ASSERT_NE(reader, nullptr);
  EXPECT_TRUE(reader->take_kernel_cache(result, kKernelName, *ctx));
}

INSTANTIATE_TEST_SUITE_P(Format,
                         LlvmOfflineCacheTest,
                         testing::Values(Format::LL, Format::BC));

}  // namespace
}  // namespace taichi::lang

#endif  // #if defined(TI_PLATFORM_LINUX) || defined(TI_PLATFORM_WINDOWS)
#endif  // #ifdef TI_WITH_LLVM
