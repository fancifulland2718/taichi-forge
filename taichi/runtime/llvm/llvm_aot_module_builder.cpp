#include "taichi/runtime/llvm/llvm_aot_module_builder.h"

#include <algorithm>
#include <fstream>
#include <set>
#include "llvm/Transforms/Utils/Cloning.h"
#include "taichi/runtime/program_impls/llvm/llvm_program.h"
#include "taichi/runtime/llvm/aot_graph_data.h"
#include "taichi/runtime/llvm/llvm_aot_metadata.h"
#include "taichi/runtime/llvm/aot_kernel_contract.h"
#include "taichi/runtime/llvm/aot_cpu_range.h"
#include "taichi/codegen/llvm/compiled_kernel_data.h"
#include "taichi/codegen/llvm/range_dispatch.h"
#include "taichi/codegen/llvm/cuda_graph_gate.h"
#include "taichi/program/kernel_compile_request.h"
#include "taichi/runtime/llvm/runtime_context_abi.h"
#include "taichi/runtime/llvm/array_layout_abi.h"
#include "taichi/runtime/llvm/llvm_module_codec.h"
#include "llvm/Support/raw_ostream.h"
#include "taichi/runtime/llvm/aot_artifact_integrity.h"
#include "taichi/runtime/llvm/aot_snode_relocation.h"
#include "taichi/runtime/llvm/aot_snode_resources.h"
#include "taichi/runtime/llvm/aot_code_units.h"
#include "taichi/runtime/llvm/function_code_cache.h"
#include "taichi/runtime/llvm/aot_ir_finalizer.h"
#include "taichi/runtime/llvm/llvm_module_options.h"
#include "taichi/analysis/offline_cache_util.h"
#if defined(TI_WITH_CUDA)
#include "taichi/runtime/cuda/jit_cuda.h"
#include "taichi/runtime/cuda/cuda_artifact_provider.h"
#endif

namespace taichi::lang {

namespace {
// Same ordinal table as unified unit_imports.json. The sorted physical
// kernel keys own these rows. Aliases refer to the canonical key.
struct DeviceImports {
  std::vector<std::string> units;
  std::vector<std::vector<int>> roots;
  TI_IO_DEF(units, roots);
};

void prepare_cleanup_layout(llvm::Module &module, Arch arch) {
  const auto layout = TaichiLLVMContext::get_data_layout(arch);
  TI_ERROR_IF(
      !module.getDataLayoutStr().empty() && module.getDataLayout() != layout,
      "AOT cleanup target/layout mismatch");
  module.setDataLayout(layout);
}
}  // namespace

LlvmAotModuleBuilder::LlvmAotModuleBuilder(
    KernelCompilationManager &compilation_manager,
    const CompileConfig &compile_config,
    LlvmProgramImpl *prog,
    const DeviceCapabilityConfig &caps)
    : compilation_manager_(compilation_manager),
      compile_config_(compile_config),
      prog_(prog),
      caps_(caps),
      explicit_cuda_target_(
          caps.contains(DeviceCapability::cuda_compute_capability)) {
  caps_ = resolve_kernel_target(compile_config_.arch, caps, CompilePurpose::aot).capabilities;
}

void LlvmAotModuleBuilder::set_artifact_format(const std::string &format) {
  TI_ERROR_IF(compile_options_frozen_,
              "AOT artifact format must be selected before exporting kernels.");
  TI_ERROR_IF(format != "bc" && format != "bc-library" && !LLVM::is_cuda_aot_artifact_format(format),
              "Unsupported LLVM AOT artifact format '{}'", format);
  TI_ERROR_IF(LLVM::is_cuda_aot_artifact_format(format) &&
                  compile_config_.arch != Arch::cuda,
              "AOT PTX/cubin artifacts require CUDA");
  TI_ERROR_IF(format == "cubin" && !explicit_cuda_target_,
              "AOT cubin requires an explicit cuda_compute_capability in caps");
  TI_ERROR_IF(format == "bc-library" && compile_config_.arch != Arch::cuda &&
                  compile_config_.arch != Arch::x64,
              "AOT bitcode libraries require x64 or CUDA");
  artifact_format_ = format;
  function_code_cache_ = format == "bc-library"
      ? std::make_shared<LLVM::FunctionCodeCache>() : nullptr;
  // Finalize library artifacts on private copies before publication.
  // Per-module effective options still preserve explicit opt_level=0.
  ir_finalizer_ = format == "bc-library"
      ? std::make_shared<LLVM::AotIRFinalizer>() : nullptr;
}

void LlvmAotModuleBuilder::set_ir_cleanup_for_testing(bool enabled) {
  TI_ERROR_IF(compile_options_frozen_,
              "AOT cleanup must be selected before exporting kernels");
  TI_ERROR_IF(
      enabled && artifact_format_ != "bc" && artifact_format_ != "bc-library",
      "AOT IR cleanup requires bitcode");
  ir_finalizer_ = enabled ? std::make_shared<LLVM::AotIRFinalizer>() : nullptr;
}

void LlvmAotModuleBuilder::enable_streaming_exports() {
  AotModuleBuilder::enable_streaming_exports();
  if (streaming_compilation_manager_)
    return;
  streaming_compilation_manager_ = prog_->make_kernel_compilation_manager();
}

void LlvmAotModuleBuilder::seal_kernel_export_per_backend(
    const std::string &identifier) {
  if (!streaming_compilation_manager_)
    return;
  const auto &name = kernel_names_.at(identifier);
  auto &compiled = cache_.kernels.at(name).compiled_data;
  if (compiled.module) {
    if (artifact_format_ == "bc-library") {
      if (ir_finalizer_) {
        // This module is already an AOT-owned clone (add_kernel_impl). Only
        // argument-only units can be finalized before resource relocation.
        prepare_cleanup_layout(*compiled.module, compile_config_.arch);
        ir_finalizer_->export_units(
            *compiled.module,
            LLVMModuleOptions::read(*compiled.module, compile_config_)
                    .opt_level > 0,
            false);
      } else {
        LLVM::export_code_units(
            *compiled.module,
            [&](const std::string &unit, const std::string &bytes) {
              const auto [item, inserted] =
                  sealed_code_units_.emplace(unit, bytes);
              TI_ERROR_IF(!inserted && item->second != bytes,
                          "Conflicting AOT code unit {}", unit);
            },
            false);
      }
    }
    std::string bytes;
    llvm::raw_string_ostream output(bytes);
    encode_llvm_module(*compiled.module, output, LLVMModuleEncoding::bitcode);
    output.flush();
    sealed_bitcode_.emplace(name, std::move(bytes));
    compiled.module.reset();
    compiled.module_context_owner.reset();
  }
  // Code is already atomically published. Release build-owned IR now, and
  // flush its metadata index once at archive time, avoiding a growing rewrite
  // after every asset. Alias lookup retains the original target identity.
  streaming_compilation_manager_->release_build_cache();
}

std::map<std::string, std::uint64_t>
LlvmAotModuleBuilder::streaming_export_statistics() {
  if (!streaming_compilation_manager_)
    return ir_finalizer_ ? ir_finalizer_->statistics()
                         : std::map<std::string, std::uint64_t>{};
  const auto stats =
      streaming_compilation_manager_->executable_lifecycle_statistics(false);
  std::uint64_t resident = 0, bytes = 0;
  for (const auto &[_, kernel] : cache_.kernels)
    resident += kernel.compiled_data.module != nullptr;
  for (const auto &[_, bitcode] : sealed_bitcode_)
    bytes += bitcode.size();
  std::uint64_t unit_bytes = 0;
  for (const auto &[_, bitcode] : sealed_code_units_)
    unit_bytes += bitcode.size();
  std::map<std::string, std::uint64_t> result = {{"resident_ir_modules", resident},
          {"serialized_code_bytes", bytes},
          {"serialized_code_unit_bytes", unit_bytes},
          {"shared_code_units", sealed_code_units_.size()},
          {"physical_code_entries", cache_.kernels.size()},
          {"resident_templates", stats.resident_templates},
          {"compiler_invocations", stats.compiler_invocations},
          {"disk_loads", stats.disk_loads},
          {"memory_cache_hits", stats.memory_cache_hits + stats.loaded_cache_hits}};
  if (function_code_cache_)
    result.merge(function_code_cache_->statistics());
  if (ir_finalizer_) {
    result.erase("shared_code_units");
    result.erase("serialized_code_unit_bytes");
    result.merge(ir_finalizer_->statistics());
  }
  return result;
}

std::unique_ptr<llvm::Module> LlvmAotModuleBuilder::load_kernel_module(
    const std::string &name,
    std::shared_ptr<llvm::LLVMContext> &context_owner) const {
  const auto &compiled = cache_.kernels.at(name).compiled_data;
  if (compiled.module) {
    context_owner = compiled.module_context_owner;
    return llvm::CloneModule(*compiled.module);
  }
  const auto &bytes = sealed_bitcode_.at(name);
  // A private context also releases LLVM's interned types/constants after
  // writing this asset; parsing into the Program context would retain them.
  context_owner = std::make_shared<llvm::LLVMContext>();
  auto decoded = decode_llvm_module(llvm::MemoryBufferRef(bytes, name),
                                    *context_owner, LLVMModuleEncoding::bitcode);
  if (!decoded)
    TI_ERROR("Cannot decode sealed AOT kernel {}: {}", name,
              llvm::toString(decoded.takeError()));
  return std::move(*decoded);
}

void LlvmAotModuleBuilder::dump(const std::string &output_dir,
                                const std::string &filename) const {
  LlvmOfflineCacheFileWriter writer;
  LlvmOfflineCache exported;
  // dump() must preserve the producer for another directory/archive or a later
  // add(). Copy metadata now; clone and transform only the current kernel
  // below.
  exported.fields = cache_.fields;
  for (const auto &[name, kernel] : cache_.kernels)
    exported.kernels.emplace(name, kernel.clone_metadata());
  LLVM::LlvmAotMetadata metadata;
  metadata.schema_version = LLVM::kLlvmAotSchemaVersion;
  metadata.kernel_format = artifact_format_;
  bool relocatable =
      !cache_.fields.empty() &&
      (arch_is_cpu(compile_config_.arch) || compile_config_.arch == Arch::cuda);
  std::map<int, int> tree_mapping;
  bool sparse = false;
  for (const auto &[id, field] : cache_.fields) {
    tree_mapping.emplace(id, id);
    for (const auto &node : field.snode_metas) {
      sparse |= !LLVM::is_dense_aot_snode(node.type);
      relocatable &= LLVM::is_relocatable_aot_snode(node.type, true);
    }
  }
  for (const auto &[name, kernel] : cache_.kernels) {
    for (const auto &task : kernel.compiled_data.tasks) {
      relocatable &= LLVM::is_relocatable_aot_task(task.task_type, true);
    }
  }
  if (relocatable) {
    const auto list_trees = LLVM::aot_element_list_tree_ids(
        cache_, !compile_config_.demote_dense_struct_fors);
    int local_id = 0;
    for (auto &[producer, local] : tree_mapping)
      local = local_id++;
    decltype(exported.fields) fields;
    for (auto &[producer, field] : exported.fields) {
      field.tree_id = tree_mapping.at(producer);
      fields.emplace(field.tree_id, std::move(field));
    }
    exported.fields = std::move(fields);
    // v2 qualifies CUDA's serially latched listgen decision for fixed replay.
    // Old sparse_v1 artifacts remain valid for ordinary execution only.
    if (!compile_config_.demote_dense_struct_fors && !list_trees.empty()) {
      metadata.resource_binding = "list_v1";
    } else if (sparse) {
      metadata.resource_binding =
          compile_config_.arch == Arch::cuda ? "sparse_v2" : "sparse_v1";
    } else {
      metadata.resource_binding = "dense_v1";
    }
  }
  TI_ERROR_IF(!initial_root_data_.empty() && (!relocatable || sparse),
              "AOT initial root state requires relocatable dense trees.");
  TI_ERROR_IF(!root_storage_views_.empty() && (!relocatable || sparse),
              "AOT root storage views require relocatable dense trees.");
  aot::write_root_storage_views(root_storage_views_, tree_mapping, output_dir);
  for (const auto &[producer, entry] : initial_root_data_) {
    const auto field = cache_.fields.find(producer);
    TI_ERROR_IF(
        field == cache_.fields.end() || field->second.root_size != entry.size,
        "AOT initial root state references an absent or incompatible "
        "tree {}.",
        producer);
    auto local = entry;
    local.tree_id = tree_mapping.at(producer);
    metadata.initial_root_data.push_back(std::move(local));
  }
  std::set<std::string> emitted_units;
  std::map<std::string, std::vector<std::string>> imports;
  auto prepare_module = [&](LlvmOfflineCache::KernelCacheData &kernel) {
    auto module = load_kernel_module(kernel.kernel_key,
                                     kernel.compiled_data.module_context_owner);
    // Preserve the original conservative runtime contract before relocation or
    // cleanup. Reading it here avoids decoding every sealed root again, and
    // remains local to this dump so repeated saves and later add() stay valid.
    const auto state = LLVM::runtime_state_use(*module);
    auto arrays = LLVM::runtime_affine_arrays(*module);
    if (!arrays.empty())
      metadata.kernel_runtime_affine_arrays.emplace(kernel.kernel_key,
                                                    std::move(arrays));
    if (state)
      metadata.kernel_runtime_state.emplace(kernel.kernel_key, state);
    const auto view_abi = LLVM::sparse_runtime_view_abi(*module);
    if (view_abi)
      metadata.kernel_sparse_runtime_view_abis.emplace(kernel.kernel_key,
                                                      view_abi);
    if (relocatable) {
      LLVM::remap_aot_kernel_tree_ids(*module, kernel, tree_mapping);
    } else {
      // Unsupported layouts/tasks and legacy targets retain embedded IDs.
      LLVM::resolve_aot_tree_ids(*module, tree_mapping);
    }
    if (ir_finalizer_) {
      prepare_cleanup_layout(*module, compile_config_.arch);
      const bool optimize =
          LLVMModuleOptions::read(*module, compile_config_).opt_level > 0;
      if (artifact_format_ == "bc-library")
        ir_finalizer_->export_units(*module, optimize, true);
      const bool preserve_cpu_chunks = optimize && arch_is_cpu(compile_config_.arch);
      if (preserve_cpu_chunks)
        LLVM::unseal_cpu_chunk_counts(*module);
      ir_finalizer_->finalize_root(module, optimize);
      if (preserve_cpu_chunks)
        LLVM::seal_cpu_chunk_counts(*module);
      ir_finalizer_->emit_dependencies(*module, [&](const std::string &name,
                                                    const std::string &bytes) {
        imports[kernel.kernel_key].push_back(name);
        if (!emitted_units.insert(name).second)
          return;
        taichi::create_directories(taichi::join_path(output_dir, "code_units"));
        std::ofstream output(taichi::join_path(output_dir, name),
                             std::ios::binary);
        output.write(bytes.data(), bytes.size());
        TI_ERROR_IF(!output, "Cannot write finalized AOT code unit {}", name);
      });
    } else if (artifact_format_ == "bc-library")
      LLVM::export_code_units(*module, output_dir);
    return module;
  };
  if (!sealed_code_units_.empty()) {
    taichi::create_directories(taichi::join_path(output_dir, "code_units"));
    for (const auto &[name, bytes] : sealed_code_units_) {
      std::ofstream output(taichi::join_path(output_dir, name), std::ios::binary);
      output.write(bytes.data(), bytes.size());
      TI_ERROR_IF(!output, "Cannot write sealed AOT code unit {}", name);
    }
  }
  writer.set_data(std::move(exported));
  if (LLVM::is_cuda_aot_artifact_format(artifact_format_)) {
#if defined(TI_WITH_CUDA)
    metadata.schema_version = LLVM::kCudaPtxAotSchemaVersion;
    const CUDACodegenTarget target{
        fmt::format("sm_{}", caps_.get(DeviceCapability::cuda_compute_capability)),
        fmt::format("+ptx{}", caps_.get(DeviceCapability::cuda_ptx_version))};
    writer.dump(
        output_dir, LlvmOfflineCache::Format::CUDAArtifact, false,
        [&](const std::string &prefix,
            LlvmOfflineCache::KernelCacheData &kernel) {
          auto &compiled = kernel.compiled_data;
          const int max_reg = compiled.cuda_max_registers < 0
                                  ? compile_config_.gpu_max_reg
                                  : compiled.cuda_max_registers;
          auto &item = metadata.cuda_artifacts[kernel.kernel_key];
          if (relocatable) {
            LLVM::prepare_ptx_tree_relocations(*compiled.module);
          }
          auto artifact = compile_cuda_kernel_artifact(
              compiled.module, compile_config_, target, max_reg,
              JITModuleRole::user_kernel);
          if (artifact_format_ == "cubin") {
            artifact = cuda::compile_cuda_aot_cubin(std::move(artifact),
                                                    compile_config_);
            metadata.cuda_cubin_providers[kernel.kernel_key] =
                artifact.provider_identity;
          }
          const auto path = prefix + "." + artifact_format_;
          std::ofstream out(path, std::ios::binary | std::ios::trunc);
          TI_ERROR_IF(!out, "Cannot write CUDA AOT artifact {}", path);
          out.write(artifact.payload.data(), artifact.code_size());
          out.close();
          TI_ERROR_IF(!out, "Failed to write CUDA AOT artifact {}", path);
          item.sha256 = LLVM::aot_artifact_sha256(
              llvm::StringRef(artifact.payload.data(), artifact.code_size()));
          item.size = artifact.code_size();
          item.entry_names = artifact.entry_names;
          item.tree_relocations = artifact.aot_tree_relocations;
          item.target_identity = artifact.target_identity;
          item.max_registers = artifact.max_registers;
          item.fast_math = artifact.fast_math;
          item.llvm_opt_level = artifact.llvm_opt_level;
          if (relocatable || artifact_format_ == "cubin")
            item.contract_sha256 = LLVM::aot_cuda_contract_sha256(item);
          return artifact.code_size();
        },
        prepare_module);
    metadata.abi_sha256 = LLVM::aot_artifact_sha256(LLVM::read_aot_artifact(
        taichi::join_path(output_dir, "metadata.tcb")));
#else
    TI_ERROR("PTX export requires a build with CUDA support");
#endif
  } else {
    writer.dump(output_dir, LlvmOfflineCache::Format::BC, false, {},
                prepare_module);
    if (!emitted_units.empty()) {
      DeviceImports table;
      std::map<std::string, int> slots;
      for (const auto &path : emitted_units) {
        slots.emplace(path, static_cast<int>(table.units.size()));
        table.units.push_back(path.substr(11, 64));
      }
      for (const auto &[symbol, kernel] : cache_.kernels)
        imports.try_emplace(symbol);
      for (const auto &[symbol, files] : imports) {
        auto &row = table.roots.emplace_back();
        for (const auto &file : files)
          row.push_back(slots.at(file));
        std::sort(row.begin(), row.end());
      }
      std::ofstream out(taichi::join_path(output_dir, "unit_imports.json"),
                        std::ios::binary | std::ios::trunc);
      out << liong::json::print(liong::json::serialize(table));
      out.close();
      TI_ERROR_IF(!out, "Cannot write device LLVM import table");
    }
  }
  if (relocatable) {
    metadata.schema_version = LLVM::kRelocatableLlvmAotSchemaVersion;
    metadata.abi_sha256 = LLVM::aot_artifact_sha256(
        LLVM::read_aot_artifact(taichi::join_path(output_dir, "metadata.tcb")));
  }
  if (artifact_format_ == "cubin") {
    metadata.schema_version = LLVM::kCudaCubinAotSchemaVersion;
  }
  if (!metadata.initial_root_data.empty()) {
    metadata.schema_version = LLVM::kInitialRootDataAotSchemaVersion;
  }
  if (compile_config_.arch == Arch::cuda) {
    for (const auto capability : {
             DeviceCapability::cuda_compute_capability,
             DeviceCapability::cuda_ptx_version,
         }) {
      metadata.required_caps[to_string(capability)] = caps_.get(capability);
    }
  }
  if (!kernel_launch_abis_.empty()) {
    metadata.schema_version = LLVM::kKernelLaunchAbiAotSchemaVersion;
    metadata.kernel_launch_abis = kernel_launch_abis_;
    if (metadata.abi_sha256.empty()) {
      metadata.abi_sha256 = LLVM::aot_artifact_sha256(LLVM::read_aot_artifact(
          taichi::join_path(output_dir, "metadata.tcb")));
    }
    metadata.launch_abi_sha256 = LLVM::aot_launch_abi_sha256(metadata);
  }
  if (!metadata.kernel_runtime_state.empty() || !metadata.kernel_runtime_affine_arrays.empty()) {
    if (metadata.abi_sha256.empty())
      metadata.abi_sha256 = LLVM::aot_artifact_sha256(LLVM::read_aot_artifact(
          taichi::join_path(output_dir, "metadata.tcb")));
    if (!metadata.kernel_runtime_state.empty())
      metadata.runtime_state_sha256 = LLVM::aot_runtime_state_sha256(metadata);
    if (!metadata.kernel_runtime_affine_arrays.empty())
      metadata.array_layout_sha256 = LLVM::aot_array_layout_sha256(metadata);
  }
  const bool task_launch_policy = std::any_of(
      cache_.kernels.begin(), cache_.kernels.end(), [](const auto &entry) {
        const auto &tasks = entry.second.compiled_data.tasks;
        return std::any_of(tasks.begin(), tasks.end(), [](const auto &task) {
          return task.requested_grid_residency_waves != 0 ||
                 task.requested_range_work_per_thread_target != 1;
        });
      });
  if (task_launch_policy) {
    TI_ERROR_IF(compile_config_.arch != Arch::cuda ||
                    metadata.kernel_launch_abis.empty(),
                "AOT task launch policy requires the current CUDA launch ABI");
    metadata.schema_version = LLVM::kTaskLaunchPolicyAotSchemaVersion;
  }
  metadata.schema_version = LLVM::kDynamicSharedAotSchemaVersion;
  if (metadata.abi_sha256.empty())
    metadata.abi_sha256 = LLVM::aot_artifact_sha256(LLVM::read_aot_artifact(
        taichi::join_path(output_dir, "metadata.tcb")));
  for (const auto &[name, code] : kernel_names_) {
    if (name != code)
      metadata.kernel_aliases.emplace(name, code);
  }
  for (const auto &[name, tasks] : range_selections_)
    metadata.device_range_dispatch.push_back({name, 1, tasks});
  if (!metadata.kernel_aliases.empty() || !metadata.device_range_dispatch.empty()) {
    if (metadata.abi_sha256.empty())
      metadata.abi_sha256 = LLVM::aot_artifact_sha256(LLVM::read_aot_artifact(
          taichi::join_path(output_dir, "metadata.tcb")));
    metadata.kernel_entry_sha256 = LLVM::aot_kernel_entry_sha256(metadata);
  }
  const std::string json =
      liong::json::print(liong::json::serialize(metadata));
  std::fstream f(taichi::join_path(output_dir,
                                  LLVM::kLlvmAotMetadataFilename),
                 std::ios::trunc | std::ios::out);
  TI_ERROR_IF(!f.is_open(), "Cannot write LLVM AOT metadata in {}",
              output_dir);
  f.write(json.data(), json.size());

  dump_graph(output_dir);
  aot::write_struct_layout_artifact(ndarray_layouts_, output_dir);
  aot::write_value_parameter_artifact(value_parameters_, output_dir);
  aot::write_argument_origin_artifact(argument_origins_, output_dir);
  exported_tree_bindings_ = tree_mapping;
  if (streaming_compilation_manager_)
    streaming_compilation_manager_->dump();
}

const std::vector<int> &LlvmAotModuleBuilder::kernel_snode_tree_ids(
    const std::string &identifier) const {
  const auto found = kernel_names_.find(identifier);
  TI_ERROR_IF(found == kernel_names_.end(), "Unknown AOT kernel export '{}'.",
              identifier);
  return cache_.kernels.at(found->second).used_snode_tree_ids;
}

void LlvmAotModuleBuilder::add_per_backend(const std::string &identifier,
                                           Kernel *kernel) {
  add_kernel_impl(identifier, kernel, "ordinary");
}

void LlvmAotModuleBuilder::add_with_launch_abi_per_backend(
    const std::string &identifier,
    Kernel *kernel,
    const std::string &launch_abi) {
  TI_ERROR_IF(compile_config_.arch != Arch::cuda ||
                  launch_abi != cuda::kGraphGateLaunchABI,
              "Unsupported AOT kernel launch ABI '{}' for this backend",
              launch_abi);
  add_kernel_impl(identifier, kernel, launch_abi);
}

KernelCompileRequest LlvmAotModuleBuilder::build_request(Kernel *kernel) const {
  auto config = compile_config_;
  config.llvm_aot_relocatable_roots =
      arch_is_cpu(config.arch) || config.arch == Arch::cuda;
  return resolve_kernel_compile_request(
      config, caps_, kernel->get_compile_tier_override(), CompilePurpose::aot,
      compile_options_);
}

std::string LlvmAotModuleBuilder::cpu_build_object_key(
    const std::string &name, Kernel *kernel) const {
  if (!arch_is_cpu(compile_config_.arch) || !compile_config_.offline_cache ||
      !LLVM::is_llvm_aot_bitcode_format(artifact_format_) || !streaming_compilation_manager_ ||
      kernel->get_offload_execution_plan() ||
      argument_origins_.count(name) || !kernel_snode_tree_ids(name).empty())
    return {};
  const auto request = build_request(kernel);
  auto key = kernel->get_or_create_kernel_key_for_cache(request.config(),
                                                        request.device_caps());
  return aot::build_object_record(std::move(key), name, value_parameters_);
}

bool LlvmAotModuleBuilder::restore_cpu_build_object(const std::string &name,
                                                    const std::string &record) {
  if (!arch_is_cpu(compile_config_.arch) || !compile_config_.offline_cache ||
      !LLVM::is_llvm_aot_bitcode_format(artifact_format_) || !streaming_compilation_manager_ ||
      kernel_names_.count(name))
    return false;
  const auto separator = record.find('\n');
  const auto key = record.substr(0, separator);
  auto object = streaming_compilation_manager_->load_build_object(
      key, compile_config_.arch);
  auto *llvm_object = dynamic_cast<LLVM::CompiledKernelData *>(object.get());
  if (!llvm_object || llvm_object->has_snode_tree_dependencies())
    return false;
  llvm_object->set_kernel_identity(key);
  const auto &data = llvm_object->get_internal_data();
  if (!aot::restore_build_object_values(record, name, data.args_type, value_parameters_))
    return false;
  const auto &body = data.compiled_data;
  const auto identity = key + "\nordinary\n" +
      liong::json::print(liong::json::serialize(body));
  const auto existing = kernel_identities_.find(identity);
  record_sealed_kernel_export(name, data.graph_metadata);
  if (existing != kernel_identities_.end()) {
    kernel_names_.emplace(name, existing->second);
  } else {
    // Use the same LLVM module clone as a fresh export. Moving a deserialized
    // module directly changes bitcode ordering and its published content hash.
    store_physical_kernel(name, identity, data);
    object.reset();
    seal_kernel_export_per_backend(name);
  }
  return true;
}

void LlvmAotModuleBuilder::add_kernel_impl(const std::string &identifier,
                                         Kernel *kernel,
                                         const std::string &launch_abi) {
  const auto request = build_request(kernel);
  const auto request_key = kernel->get_or_create_kernel_key_for_cache(
      request.config(), request.device_caps());
  const LLVM::CompiledKernelData *artifact = nullptr;
  auto facts = kernel_export_facts_.find(request_key);
  if (facts == kernel_export_facts_.end()) {
    artifact = &compile_kernel(kernel, request);
    TI_ASSERT(artifact->kernel_identity() == request_key);
    const auto &compiled = artifact->get_internal_data().compiled_data;
    facts = kernel_export_facts_.emplace(
        request_key,
        KernelExportFacts{compiled.tasks, compiled.cuda_max_registers,
                          LLVM::runtime_context_abi(*compiled.module),
                          artifact->graph_metadata()}).first;
  }
  record_kernel_resource_effects(identifier, facts->second.resource_effects);
  LLVMCompiledKernel projected;
  projected.tasks = facts->second.tasks;
  projected.cuda_max_registers = facts->second.cuda_max_registers;
  std::vector<std::uint32_t> range_tasks;
  if (const auto &plan = kernel->get_offload_execution_plan(); plan) {
    LLVM::project_aot_task_launch_policy(projected, *plan, compile_config_.arch);
    range_tasks = plan->device_range_tasks;
  }
  if (!range_tasks.empty()) {
    TI_ERROR_IF(compile_config_.arch != Arch::cuda || launch_abi != "ordinary" ||
                    facts->second.runtime_context_abi !=
                        LLVM::kRuntimeContextABI,
                "AOT device range requires an ordinary CUDA context kernel");
    LLVM::validate_device_range_selection(projected.tasks, range_tasks,
                                          taichi_global_tmp_buffer_size);
  }
  // Compiled identity includes target/options/relocation. The projection adds
  // entry launch facts; range selection intentionally remains outside code.
  const auto identity = request_key + "\n" + launch_abi + "\n" +
      liong::json::print(liong::json::serialize(projected));
  const auto existing = kernel_identities_.find(identity);
  const auto named = kernel_names_.find(identifier);
  if (named != kernel_names_.end()) {
    const auto selected = range_selections_.find(identifier);
    const std::vector<std::uint32_t> empty;
    TI_ERROR_IF(existing == kernel_identities_.end() ||
                    existing->second != named->second ||
                    (selected == range_selections_.end() ? empty : selected->second) != range_tasks,
                "LLVM AOT export '{}' refers to a different kernel or policy", identifier);
    return;
  }
  if (existing != kernel_identities_.end()) {
    kernel_names_.emplace(identifier, existing->second);
    if (!range_tasks.empty())
      range_selections_.emplace(identifier, std::move(range_tasks));
    return;
  }
  // Clone IR only for a new physical payload; aliases never retain another
  // module. dump() retains its separate relocation/mangling transaction.
  if (!artifact)
    artifact = &compile_kernel(kernel, request);
  auto compiled = artifact->get_internal_data();
  compiled.compiled_data.tasks = std::move(projected.tasks);
  if (launch_abi == cuda::kGraphGateLaunchABI) {
    TI_ERROR_IF(!compiled.rets.empty() ||
                    std::any_of(compiled.compiled_data.tasks.begin(),
                                compiled.compiled_data.tasks.end(),
                                [](const auto &task) { return task.one_to_one; }),
                "AOT Graph gated code requires void, non-bounded kernels");
    compiled.compiled_data =
        LLVM::make_cuda_graph_gated_kernel(compiled.compiled_data);
  }
  store_physical_kernel(identifier, identity, std::move(compiled));
  if (!range_tasks.empty())
    range_selections_.emplace(identifier, std::move(range_tasks));
}

void LlvmAotModuleBuilder::store_physical_kernel(
    const std::string &identifier, const std::string &identity,
    LLVM::CompiledKernelData::InternalData compiled) {
  const std::string compiled_launch_abi =
      LLVM::compiled_kernel_launch_abi(*compiled.compiled_data.module);
  LlvmOfflineCache::KernelCacheData kcache(std::move(compiled));
  kcache.kernel_key = identifier;
  // A callable artifact must contain the layouts of every tree it accesses,
  // including gradient trees. add_field() is optional name publication, not a
  // prerequisite for making the kernel's storage dependencies deployable.
  for (int tree_id : kcache.used_snode_tree_ids) {
    if (cache_.fields.find(tree_id) == cache_.fields.end()) {
      cache_.fields.emplace(tree_id, prog_->get_cached_field(tree_id));
    }
  }
  // AOT archives reuse the offline cache format, which reserves zero for
  // missing timestamps. Packaged kernels have no eviction age.
  kcache.last_used_at = kcache.created_at = 1;
  cache_.kernels[identifier] = std::move(kcache);
  kernel_names_.emplace(identifier, identifier);
  kernel_identities_.emplace(identity, identifier);
  if (compiled_launch_abi == "ordinary")
    kernel_launch_abis_.erase(identifier);
  else
    kernel_launch_abis_[identifier] = compiled_launch_abi;
}

void LlvmAotModuleBuilder::add_per_backend_tmpl(const std::string &identifier,
                                                const std::string &key,
                                                Kernel *kernel) {
  add_per_backend(identifier + "__tmpl__" + key, kernel);
}

void LlvmAotModuleBuilder::add_field_per_backend(const std::string &identifier,
                                                 const SNode *rep_snode,
                                                 bool is_scalar,
                                                 DataType dt,
                                                 std::vector<int> shape,
                                                 int row_num,
                                                 int column_num) {
  // Field refers to a leaf node(Place SNode) in a SNodeTree.
  // It makes no sense to just serialize the leaf node or its corresponding
  // branch. Instead, the minimal unit we have to serialize is the entire
  // SNodeTree. Note that SNodeTree's uses snode_tree_id as its identifier,
  // rather than the field's name. (multiple fields may end up referring to the
  // same SNodeTree)

  // 1. Find snode_tree_id
  int snode_tree_id = rep_snode->get_snode_tree_id();

  // 2. Fetch Cache from the Program
  // Kernel compilation is not allowed until all the Fields are finalized,
  // so we finished SNodeTree compilation during AOTModuleBuilder construction.
  //
  // By the time "add_field_per_backend()" is called,
  // SNodeTrees should have already been finalized,
  // with compiled info stored in LlvmProgramImpl::cache_data_.
  TI_ASSERT(prog_ != nullptr);
  LLVM::SNodeTreeLayout field_cache = prog_->get_cached_field(snode_tree_id);

  // 3. Update AOT Cache
  cache_.fields[snode_tree_id] = std::move(field_cache);
}

const LLVM::CompiledKernelData &LlvmAotModuleBuilder::compile_kernel(
    Kernel *kernel, const KernelCompileRequest &request) {
  auto &manager = streaming_compilation_manager_ ? *streaming_compilation_manager_
                                                : compilation_manager_;
  LLVM::FunctionCodeScope functions(kernel, function_code_cache_,
      function_code_cache_
          ? get_hashed_offline_cache_key_context(request.config(),
                                                request.device_caps(), nullptr) +
                kernel->optimization_spec_cache_key()
          : "");
  const auto &ckd = manager.load_or_compile(
      request, *kernel);
  TI_ASSERT(arch_uses_llvm(ckd.arch()));
  return dynamic_cast<const LLVM::CompiledKernelData &>(ckd);
}

}  // namespace taichi::lang
