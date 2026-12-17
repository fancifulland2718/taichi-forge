#include "gtest/gtest.h"
#include "taichi/codegen/spirv/spirv_ir_builder.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/rhi/vulkan/vulkan_device_creator.h"
#include "taichi/rhi/vulkan/vulkan_loader.h"
#include "taichi/rhi/vulkan/vulkan_pipeline_diagnostics.h"
#include "taichi/runtime/gfx/aot_graph_data.h"
#include "taichi/runtime/gfx/aot_metadata_rows.h"
#include "taichi/runtime/gfx/aot_module_loader_impl.h"

namespace taichi::lang {
namespace {

class MemoryAotDir : public io::VirtualDir {
 public:
  std::map<std::string, std::string> files;
  std::string short_read;
  mutable std::map<std::string, int> reads;

  bool get_file_size(const std::string &path, size_t &size) const override {
    auto it = files.find(path);
    if (it == files.end())
      return false;
    size = it->second.size();
    return true;
  }
  size_t load_file(const std::string &path,
                   void *dst,
                   size_t size) const override {
    ++reads[path];
    auto it = files.find(path);
    if (it == files.end())
      return 0;
    size = std::min(size, it->second.size());
    if (path == short_read && size)
      --size;
    std::memcpy(dst, it->second.data(), size);
    return size;
  }

  MemoryAotDir() {
    gfx::TaichiAotData data;
    data.metadata_version = gfx::TaichiAotData::kMetadataVersion;
    data.required_caps = {{"spirv_version", 0x10300}, {"spirv_has_int64", 1}};
    files["metadata.json"] = liong::json::print(liong::json::serialize(data));
    files["graphs.json"] = "[]";
  }

  void add_shader(const std::vector<uint32_t> &words) {
    gfx::TaichiAotData data;
    liong::json::deserialize(liong::json::parse(files["metadata.json"]), data);
    spirv::TaichiKernelAttributes kernel;
    kernel.name = "test";
    spirv::TaskAttributes task;
    task.name = "test_task";
    task.task_type = OffloadedTaskType::serial;
    kernel.tasks_attribs.push_back(task);
    data.kernels.push_back(kernel);
    data.kernel_metadata.emplace_back();
    files["metadata.json"] = liong::json::print(liong::json::serialize(data));
    files["test_task.spv"] = std::string(
        reinterpret_cast<const char *>(words.data()), words.size() * 4);
  }

  void add_alias(bool legacy) {
    gfx::TaichiAotData data;
    liong::json::deserialize(liong::json::parse(files["metadata.json"]), data);
    if (legacy) {
      data.metadata_version = 1;
      data.kernels.push_back(data.kernels.front());
      data.kernels.back().name = "alias";
      data.kernel_metadata.push_back(data.kernel_metadata.front());
    } else {
      data.kernel_aliases.push_back({"alias", 0});
    }
    files["metadata.json"] = liong::json::print(liong::json::serialize(data));
  }

  std::unique_ptr<aot::Module> load() {
    return gfx::make_aot_module(gfx::AotModuleParams(this, nullptr),
                                Arch::vulkan);
  }
};

TEST(GfxAotValidation, UnqueriedAtomicFeaturesStayUnknown) {
  vulkan::VulkanCapabilities caps{};
  const auto imported = vulkan::vulkan_atomic_float_diagnostics(caps);
  EXPECT_TRUE(imported["enumerated"].is_null());
  EXPECT_TRUE(imported["enabled"].is_null());
  EXPECT_TRUE(imported["logical"]["shaderBufferFloat32AtomicAdd"].is_null());

  caps.atomic_float_enumerated = false;
  caps.atomic_float_enabled = false;
  const auto absent = vulkan::vulkan_atomic_float_diagnostics(caps);
  EXPECT_FALSE(bool(absent["enumerated"]));
  EXPECT_FALSE(bool(absent["enabled"]));
  for (auto key :
       {"shaderBufferFloat32AtomicAdd", "shaderSharedFloat32AtomicAdd"}) {
    EXPECT_TRUE(absent["physical"][key].is_null());
    EXPECT_FALSE(bool(absent["logical"][key]));
  }
}

TEST(GfxAotValidation, AtomicFeatureBitsAreIndependentOfExtensionEnablement) {
  vulkan::VulkanCapabilities caps{};
  caps.atomic_float_enumerated = true;
  caps.atomic_float_enabled = false;
  caps.buffer_float32_atomic_add_feature = true;
  caps.shared_float32_atomic_add_feature = false;
  const auto disabled = vulkan::vulkan_atomic_float_diagnostics(caps);
  EXPECT_TRUE(bool(disabled["physical"]["shaderBufferFloat32AtomicAdd"]));
  EXPECT_FALSE(bool(disabled["logical"]["shaderBufferFloat32AtomicAdd"]));
  caps.atomic_float_enabled = true;
  const auto enabled = vulkan::vulkan_atomic_float_diagnostics(caps);
  EXPECT_TRUE(bool(enabled["logical"]["shaderBufferFloat32AtomicAdd"]));
  EXPECT_FALSE(bool(enabled["physical"]["shaderSharedFloat32AtomicAdd"]));
  EXPECT_FALSE(bool(enabled["logical"]["shaderSharedFloat32AtomicAdd"]));
}

TEST(GfxAotValidation, ExposesRequiredCapabilities) {
  MemoryAotDir dir;
  auto module = dir.load();
  ASSERT_FALSE(module->is_corrupted());
  EXPECT_EQ(module->get_required_caps().get(DeviceCapability::spirv_version),
            0x10300);
  EXPECT_EQ(module->get_required_caps().get(DeviceCapability::spirv_has_int64),
            1);
}

TEST(GfxAotValidation, RetiredStorageBindingPreservesSparseSlots) {
  if (!vulkan::is_vulkan_api_available())
    GTEST_SKIP();
  vulkan::VulkanDeviceCreator creator(vulkan::VulkanDeviceCreator::Params{});
  gfx::GfxRuntime::RegisterParams reg;
  reg.kernel_attribs.name = "pruned_storage";
  auto &task = reg.kernel_attribs.tasks_attribs.emplace_back();
  task.name = "pruned_task";
  task.task_type = OffloadedTaskType::serial;
  task.advisory_total_num_threads = task.advisory_num_threads_per_group = 1;
  using Type = spirv::TaskAttributes::BufferType;
  task.buffer_binds = {{Type::GlobalTmps, 5}, {Type::GlobalTmps, 6},
                       {Type::GlobalTmps, 7}};
  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10300);
  spirv::IRBuilder ir(Arch::vulkan, &caps);
  ir.init_header();
  ir.buffer_argument(ir.u32_type(), 0, 5, "first");
  ir.buffer_argument(ir.u32_type(), 0, 7, "last");
  const auto fn = ir.new_function();
  ir.start_function(fn);
  ir.make_inst(spv::OpReturn);
  ir.make_inst(spv::OpFunctionEnd);
  ir.commit_kernel_function(fn, "main", {}, {1, 1, 1});
  reg.task_spirv_source_codes.push_back(ir.finalize());
  gfx::CompiledTaichiKernel::Params p;
  p.device = creator.device();
  p.ti_kernel_attribs = &reg.kernel_attribs;
  p.spirv_bins = &reg.task_spirv_source_codes;
  gfx::CompiledTaichiKernel kernel(p);
  p.shared_code = &kernel;
  gfx::CompiledTaichiKernel view(p);
  for (auto *k : {&kernel, &view}) {
    const auto &plan = k->buffer_binding_plan(0);
    ASSERT_EQ(plan.size(), 2);
    EXPECT_EQ(plan[0].binding, 5);
    EXPECT_EQ(plan[1].binding, 7);
    EXPECT_EQ(k->ti_kernel_attribs().tasks_attribs[0].buffer_binds.size(), 3);
  }
}

TEST(GfxAotValidation, StorageLimitPreservesFirstFailureAtThirdTask) {
  if (!vulkan::is_vulkan_api_available())
    GTEST_SKIP();
  vulkan::VulkanDeviceCreator creator(vulkan::VulkanDeviceCreator::Params{});
  gfx::GfxRuntime::Params params;
  params.device = creator.device();
  gfx::GfxRuntime runtime(params);
  gfx::GfxRuntime::RegisterParams reg;
  reg.kernel_attribs.name = "reset_buffers";
  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10300);
  for (int i = 0; i < 3; ++i) {
    auto &task = reg.kernel_attribs.tasks_attribs.emplace_back();
    task.name = "unified_fixture_" + std::to_string(i);
    task.task_type = OffloadedTaskType::serial;
    task.advisory_total_num_threads = task.advisory_num_threads_per_group = 1;
    spirv::IRBuilder ir(Arch::vulkan, &caps);
    ir.init_header();
    if (i == 2) {
      ir.buffer_argument(ir.u32_type(), 0, 0, "temporary");
      task.buffer_binds = {{spirv::TaskAttributes::BufferType::GlobalTmps, 0}};
    }
    const auto fn = ir.new_function();
    ir.start_function(fn);
    ir.make_inst(spv::OpReturn);
    ir.make_inst(spv::OpFunctionEnd);
    ir.commit_kernel_function(fn, "main", {}, {1, 1, 1});
    reg.task_spirv_source_codes.push_back(ir.finalize());
  }

  auto &limits = creator.device()->vk_caps();
  const auto original = limits;
  const auto kernels = runtime.debug_registered_kernel_count();
  const auto pipelines = runtime.debug_unique_pipeline_count();
  for (bool uab : {false, true}) {
    if (uab && !original.descriptor_storage_buffer_update_after_bind)
      continue;
    gfx::AotKernelRegistration registration;
    // Only task 2 needs a descriptor. Reduce the effective limits on this
    // private device for one request, then retry with normal device limits.
    limits.descriptor_update_after_bind = false;
    limits.descriptor_storage_buffer_update_after_bind = uab;
    limits.max_per_stage_descriptor_storage_buffers = 0;
    if (uab)
      limits.max_per_stage_descriptor_update_after_bind_storage_buffers = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
      try {
        registration.get(runtime, reg);
        FAIL() << "A partially constructed kernel must not be published";
      } catch (const std::invalid_argument &error) {
        const std::string reason = error.what();
        EXPECT_NE(
            reason.find("kernel 'reset_buffers', task 2 ('unified_fixture_2')"),
            std::string::npos)
            << reason;
        EXPECT_NE(reason.find("storage-buffer descriptors"), std::string::npos);
        EXPECT_NE(reason.find(uab ? "total required=1, available=0"
                                  : "ordinary required=1, available=0"),
                  std::string::npos) << reason;
        EXPECT_NE(reason.find(uab ? "update-after-bind count=1"
                                  : "update-after-bind count=0"),
                  std::string::npos) << reason;
      }
      limits = original;
      EXPECT_EQ(runtime.debug_registered_kernel_count(), kernels);
      EXPECT_EQ(runtime.debug_unique_pipeline_count(), pipelines);
    }
  }
  gfx::AotKernelRegistration fresh;
  EXPECT_NO_THROW(fresh.get(runtime, reg));
  EXPECT_EQ(runtime.debug_registered_kernel_count(), kernels + 1);
}

TEST(GfxAotValidation, DescriptorOffsetsRequireVersionAndMatchingLayout) {
  MemoryAotDir dir;
  dir.add_shader({0x07230203, 0x10300, 0, 1, 0});
  gfx::TaichiAotData data;
  liong::json::deserialize(liong::json::parse(dir.files["metadata.json"]),
                           data);
  auto json = liong::json::serialize(data.kernels[0].ctx_attribs);
  spirv::KernelContextAttributes::ArgAttributes argument;
  argument.ptype = ParameterType::kNdarray;
  argument.is_array = true;
  json["arg_attribs_vec_"] = liong::json::serialize(
      std::vector<std::pair<std::vector<int>,
                            spirv::KernelContextAttributes::ArgAttributes>>{
          {{0}, argument}});
  auto update = [&](const char *layout) {
    json["args_type_"] = liong::json::serialize(
        TypeFactory::get_instance().get_struct_type({}, layout));
    liong::json::deserialize(json, data.kernels[0].ctx_attribs);
    data.kernels[0].ctx_attribs.descriptor_array_offsets = true;
    dir.files["metadata.json"] =
        liong::json::print(liong::json::serialize(data));
    return dir.load()->is_corrupted();
  };
  EXPECT_FALSE(update("1-"));
  EXPECT_TRUE(update("1b"));
  data.metadata_version = 6;
  EXPECT_TRUE(update("1-"));
  data.metadata_version = 7;
  data.root_buffer_size = 32;
  data.root_buffer_sizes = {32};
  data.kernel_metadata[0] = {1, {0}};
  EXPECT_FALSE(update("1-"));  // Dense resources need no sparse envelope.
}

TEST(GfxAotValidation, RejectsMissingShortAndInvalidShaderReads) {
  const std::vector<uint32_t> header{0x07230203, 0x10300, 0, 1, 0};
  MemoryAotDir dir;
  dir.add_shader(header);
  ASSERT_FALSE(dir.load()->is_corrupted());
  dir.short_read = "test_task.spv";
  EXPECT_TRUE(dir.load()->is_corrupted());
  dir.short_read.clear();
  dir.files["test_task.spv"][0] = 0;
  EXPECT_TRUE(dir.load()->is_corrupted());
  dir.files["test_task.spv"].resize(4);
  EXPECT_TRUE(dir.load()->is_corrupted());
  dir.files.erase("test_task.spv");
  EXPECT_TRUE(dir.load()->is_corrupted());
}

TEST(GfxAotValidation, KernelRowStoragePreservesAbiAndResourceKinds) {
  using namespace liong::json;
  using Context = spirv::KernelContextAttributes;
  gfx::TaichiAotData data;
  data.metadata_version = 21;
  auto &kernel = data.kernels.emplace_back();
  auto ctx = serialize(kernel.ctx_attribs);
  Context::ArgAttributes arg;
  arg.indices = {1, 3};
  arg.element_shape = {2, 2};
  arg.dtype = PrimitiveTypeID::f32;
  arg.texture_lod = 2;
  ctx["arg_attribs_vec_"] = serialize(
      std::vector<std::pair<std::vector<int>, Context::ArgAttributes>>{
          {arg.indices, arg}});
  Context::RetAttributes ret;
  ret.index = 2;
  ret.offset_in_mem = 16;
  ctx["ret_attribs_vec_"] = serialize(std::vector<Context::RetAttributes>{ret});
  const auto *record = TypeFactory::get_instance().get_struct_type(
      {{PrimitiveType::i32, "n", 0}});
  const auto *arg_type = TypeFactory::get_instance().get_struct_type(
      {{record, "nested", 8}}, "1-");
  ctx["args_type_"] = serialize(arg_type);
  ctx["rets_type_"] = serialize(arg_type);
  deserialize(ctx, kernel.ctx_attribs);
  kernel.ctx_attribs.arr_access = {{{1, 3}, irpass::ExternalPtrAccess::READ}};
  kernel.ctx_attribs.grad_arr_access = {
      {{1, 3}, irpass::ExternalPtrAccess::WRITE}};
  auto &task = kernel.tasks_attribs.emplace_back();
  task.texture_binds = {{{1, 3}, 4, true, 2, false, false}};
  task.acceleration_structure_binds = {{{0}, 7}};
  data.kernels.push_back(kernel);
  const auto original = print(serialize(data));
  std::ostringstream stored;
  gfx::write_kernel_row_metadata(stored, std::move(data));
  const auto text = stored.str();
  const auto json = parse(text);
  const auto &second = json["kernels"][1]["ctx_attribs"];
  for (const auto key : {"arg_attribs_vec_", "ret_attribs_vec_", "arr_access",
                         "grad_arr_access"})
    EXPECT_EQ(print(second[key]), "[0]");
  for (const auto key : {"args_type_", "rets_type_"})
    EXPECT_EQ(print(second[key]["content"]["elements_"]), "[0]");
  for (const auto key : {"texture_binds", "acceleration_structure_binds"})
    EXPECT_EQ(print(json["kernels"][1]["tasks_attribs"][size_t(0)][key]),
              "[0]");
  gfx::TaichiAotData decoded;
  gfx::read_kernel_metadata(text.data(), text.data() + text.size(), decoded,
                            true);
  EXPECT_EQ(print(serialize(decoded)), original);
  EXPECT_THROW(gfx::read_kernel_metadata(text.data(), text.data() + text.size(),
                                         decoded, false),
               std::invalid_argument);
}

TEST(GfxAotValidation, KernelRowStoragePreservesAndValidatesReferences) {
  MemoryAotDir dir;
  dir.add_shader({0x07230203, 0x10300, 0, 1, 0});
  gfx::TaichiAotData data;
  liong::json::deserialize(liong::json::parse(dir.files["metadata.json"]),
                           data);
  using Bind = spirv::TaskAttributes::BufferBind;
  using Buffer = spirv::TaskAttributes::BufferType;
  Bind read{{Buffer::GlobalTmps}, 0, 0, Bind::kAccessRead};
  Bind write = read;
  write.access = Bind::kAccessWrite;
  data.kernels[0].tasks_attribs[0].buffer_binds = {read, write};
  data.kernels.push_back(data.kernels.front());
  data.kernels.back().name = "second";
  data.kernels.back().tasks_attribs[0].buffer_binds = {write, read};
  data.kernel_metadata.emplace_back();
  const auto original = liong::json::print(liong::json::serialize(data));
  std::ostringstream stored;
  gfx::write_kernel_row_metadata(stored, std::move(data));
  const auto text = stored.str();
  gfx::TaichiAotData decoded;
  gfx::read_kernel_metadata(text.data(), text.data() + text.size(), decoded,
                            true);
  EXPECT_EQ(original, liong::json::print(liong::json::serialize(decoded)));
  auto json = liong::json::parse(text);
  auto &binds = json["kernels"][1]["tasks_attribs"][size_t(0)]["buffer_binds"];
  EXPECT_EQ(liong::json::print(binds), "[1,0]");
  dir.files["metadata.json"] = text;
  ASSERT_FALSE(dir.load()->is_corrupted());
  auto rejected = [&] {
    dir.files["metadata.json"] = liong::json::print(json);
    return dir.load()->is_corrupted();
  };
  using liong::json::JsonValue;
  for (const auto &invalid :
       {JsonValue(-1), JsonValue(2), JsonValue(0.5), JsonValue(true)}) {
    binds[size_t(0)] = invalid;
    EXPECT_TRUE(rejected());
  }
  binds[size_t(0)] = JsonValue(1);
  json["kernels"][size_t(0)]["tasks_attribs"][size_t(0)]["buffer_binds"]
      [size_t(0)] = JsonValue(0);
  EXPECT_TRUE(rejected());  // Forward reference.
  json = liong::json::parse(text);
  json["kernels"][size_t(0)]["ctx_attribs"]["arr_access"]
      .arr.inner.emplace_back(0);
  EXPECT_TRUE(rejected());  // Index in a different row group.
  json = liong::json::parse(text);
  json["source_metadata_version"] = JsonValue(26);
  EXPECT_TRUE(rejected());
  json = liong::json::parse(text);
  json["metadata_version"] = JsonValue(24);
  EXPECT_TRUE(rejected());
  json = liong::json::parse(text);
  json["kernels"][size_t(0)].obj.inner.erase("row_storage");
  EXPECT_TRUE(rejected());
  json = liong::json::parse(text);
  json["kernels"][size_t(0)]["tasks_attribs"][size_t(0)]["buffer_binds"]
      [size_t(0)]
          .obj.inner.erase("access");
  EXPECT_TRUE(rejected());  // Losing a read/write qualifier is corruption.
  dir.files["metadata.json"] = text + "false";
  EXPECT_TRUE(dir.load()->is_corrupted());
  dir.files["metadata.json"] = "{\"kernels\":[]," + text.substr(1);
  EXPECT_TRUE(dir.load()->is_corrupted());
  dir.files["metadata.json"] = text;
  dir.short_read = "metadata.json";
  EXPECT_TRUE(dir.load()->is_corrupted());
}

TEST(GfxAotValidation, RejectsMalformedMetadata) {
  MemoryAotDir dir;
  dir.files["graphs.json"] = "{";
  EXPECT_TRUE(dir.load()->is_corrupted());
  dir.files["metadata.json"] = "{";
  EXPECT_TRUE(dir.load()->is_corrupted());
}

TEST(GfxAotValidation, OwnedSourcesDeferShaderReadsAndCacheFailures) {
  auto dir = std::make_shared<MemoryAotDir>();
  dir->add_shader({0});
  std::weak_ptr<MemoryAotDir> weak = dir;
  gfx::AotModuleParams params;
  params.source = dir;
  auto module = gfx::make_aot_module(params, Arch::vulkan);
  ASSERT_FALSE(module->is_corrupted());
  EXPECT_EQ(dir->reads["test_task.spv"], 0);
  dir.reset();
  params.source.reset();
  ASSERT_FALSE(weak.expired());
  EXPECT_EQ(module->get_kernel("absent"), nullptr);
  EXPECT_THROW(module->get_kernel("test"), aot::ArtifactLoadError);
  EXPECT_THROW(module->get_kernel("test"), aot::ArtifactLoadError);
  EXPECT_EQ(weak.lock()->reads["test_task.spv"], 1);
  module.reset();
  EXPECT_TRUE(weak.expired());
}

TEST(GfxAotValidation, AliasesShareDeferredFailuresAndLegacyEagerReads) {
  for (bool legacy : {false, true}) {
    auto dir = std::make_shared<MemoryAotDir>();
    dir->add_shader({0x07230203, 0x10300, 0, 1, 0});
    dir->add_alias(legacy);
    ASSERT_FALSE(dir->load()->is_corrupted());
    EXPECT_EQ(dir->reads["test_task.spv"], 1);
    dir->reads.clear();
    dir->files["test_task.spv"][0] = 0;
    gfx::AotModuleParams params;
    params.source = dir;
    auto module = gfx::make_aot_module(params, Arch::vulkan);
    ASSERT_FALSE(module->is_corrupted());
    EXPECT_EQ(dir->reads["test_task.spv"], 0);
    EXPECT_THROW(module->get_kernel("alias"), aot::ArtifactLoadError);
    EXPECT_THROW(module->get_kernel("test"), aot::ArtifactLoadError);
    EXPECT_EQ(dir->reads["test_task.spv"], 1);
  }
}

TEST(GfxAotValidation, RejectsInvalidAliases) {
  MemoryAotDir dir;
  dir.add_shader({0x07230203, 0x10300, 0, 1, 0});
  gfx::TaichiAotData data;
  liong::json::deserialize(liong::json::parse(dir.files["metadata.json"]),
                           data);
  for (const gfx::AotKernelAlias &alias :
       std::vector<gfx::AotKernelAlias>{{"alias", 1}, {"test", 0}, {"", 0}}) {
    data.kernel_aliases = {alias};
    dir.files["metadata.json"] =
        liong::json::print(liong::json::serialize(data));
    EXPECT_TRUE(dir.load()->is_corrupted());
  }
  data.kernel_aliases = {{"alias", 0}, {"alias", 0}};
  dir.files["metadata.json"] = liong::json::print(liong::json::serialize(data));
  EXPECT_TRUE(dir.load()->is_corrupted());
  data.kernel_aliases = {{"alias", 0}};
  data.metadata_version = 1;
  dir.files["metadata.json"] = liong::json::print(liong::json::serialize(data));
  EXPECT_TRUE(dir.load()->is_corrupted());
}

TEST(GfxAotValidation, RejectsUndeclaredRootBindings) {
  MemoryAotDir dir;
  dir.add_shader({0x07230203, 0x10300, 0, 1, 0});
  gfx::TaichiAotData data;
  liong::json::deserialize(liong::json::parse(dir.files["metadata.json"]),
                           data);
  data.metadata_version = 2;
  data.root_buffer_size = 4;
  data.root_buffer_sizes = {4};
  data.kernel_metadata[0] = {1, {0}};
  spirv::TaskAttributes::BufferBind bind;
  bind.buffer = {spirv::TaskAttributes::BufferType::Root, 0};
  data.kernels[0].tasks_attribs[0].buffer_binds = {bind};
  dir.files["metadata.json"] = liong::json::print(liong::json::serialize(data));
  EXPECT_FALSE(dir.load()->is_corrupted());
  data.kernel_metadata[0].used_snode_tree_ids.clear();
  dir.files["metadata.json"] = liong::json::print(liong::json::serialize(data));
  EXPECT_TRUE(dir.load()->is_corrupted());
  data.kernels[0].tasks_attribs[0].buffer_binds[0].buffer.root_id.clear();
  dir.files["metadata.json"] = liong::json::print(liong::json::serialize(data));
  EXPECT_TRUE(dir.load()->is_corrupted());
}

TEST(GfxAotValidation, TextureCollectionsRequireQualifiedMetadata) {
  MemoryAotDir dir;
  dir.add_shader({0x07230203, 0x10300, 0, 1, 0});
  gfx::TaichiAotData data;
  liong::json::deserialize(liong::json::parse(dir.files["metadata.json"]),
                           data);
  spirv::KernelContextAttributes::ArgAttributes argument;
  argument.ptype = ParameterType::kTextureCollection;
  argument.is_array = true;
  argument.field_dim = 1;  // total_dim(2) - element_shape.size(1).
  argument.element_shape = {3};
  auto update = [&] {
    auto json = liong::json::serialize(data.kernels[0].ctx_attribs);
    json["arg_attribs_vec_"] = liong::json::serialize(
        std::vector<std::pair<std::vector<int>,
                              spirv::KernelContextAttributes::ArgAttributes>>{
            {{0}, argument}});
    liong::json::deserialize(json, data.kernels[0].ctx_attribs);
    dir.files["metadata.json"] =
        liong::json::print(liong::json::serialize(data));
    return dir.load()->is_corrupted();
  };
  EXPECT_FALSE(update());
  data.metadata_version = 4;
  EXPECT_TRUE(update());
  data.metadata_version = 5;
  for (auto shape : {std::vector<int>{}, std::vector<int>{0},
                     std::vector<int>{-1}, std::vector<int>{2, 3}}) {
    argument.element_shape = shape;
    EXPECT_TRUE(update());
  }
  argument.element_shape = {3};
  argument.field_dim = 3;
  EXPECT_TRUE(update());
  argument.field_dim = 1;
  argument.is_array = false;
  EXPECT_TRUE(update());
  argument.is_array = true;
  argument.is_argpack = true;
  EXPECT_TRUE(update());
  argument.is_argpack = false;
  argument.format = BufferFormat::r32f;
  EXPECT_TRUE(update());
  argument.format = BufferFormat::unknown;
  argument.texture_lod = 1;
  EXPECT_TRUE(update());
}

TEST(GfxAotValidation, StorageImageArgumentsRequireQualifiedMetadata) {
  MemoryAotDir dir;
  dir.add_shader({0x07230203, 0x10300, 0, 1, 0});
  gfx::TaichiAotData data;
  liong::json::deserialize(liong::json::parse(dir.files["metadata.json"]),
                           data);
  spirv::KernelContextAttributes::ArgAttributes argument;
  argument.ptype = ParameterType::kRWTexture;
  argument.format = BufferFormat::r32u;
  argument.field_dim = 2;
  argument.texture_lod = 2;
  auto update = [&] {
    auto json = liong::json::serialize(data.kernels[0].ctx_attribs);
    json["arg_attribs_vec_"] = liong::json::serialize(
        std::vector<std::pair<std::vector<int>,
                              spirv::KernelContextAttributes::ArgAttributes>>{
            {{0}, argument}});
    liong::json::deserialize(json, data.kernels[0].ctx_attribs);
    dir.files["metadata.json"] =
        liong::json::print(liong::json::serialize(data));
    return dir.load()->is_corrupted();
  };
  EXPECT_FALSE(update());
  data.metadata_version = 2;
  EXPECT_TRUE(update());
  data.metadata_version = 4;
  argument.format = BufferFormat::unknown;
  EXPECT_TRUE(update());
  argument.format = BufferFormat::r32u;
  argument.texture_lod = -1;
  EXPECT_TRUE(update());
  argument.texture_lod = 2;
  argument.field_dim = 3;
  EXPECT_TRUE(update());
}

TEST(GfxAotValidation, SparseResourcesRequireCompleteOwnedLayouts) {
  MemoryAotDir dir;
  dir.add_shader({0x07230203, 0x10300, 0, 1, 0});
  gfx::TaichiAotData data;
  liong::json::deserialize(liong::json::parse(dir.files["metadata.json"]),
                           data);
  data.root_buffer_size = 64;
  data.root_buffer_sizes = {64, 16};
  gfx::AotSNodeTreeResources sparse, dense;
  sparse.producer_tree_id = 17;
  sparse.storage_kind = gfx::AotSNodeTreeResources::StorageKind::Sparse;
  sparse.resources.root_size = 64;
  sparse.resources.listgen_capacity_entries = 2;
  sparse.resources.snode_ids = {10, 11};
  spirv::SpirvAllocatorContract pool;
  pool.snode_id = 11;
  pool.pool_buffer_binding_id = 11;
  pool.pool_capacity = 2;
  pool.cell_stride_bytes = 4;
  pool.pool_data_offset = 4;
  sparse.resources.pointer_pools.push_back({pool, 12});
  dense.producer_tree_id = 31;
  dense.resources.root_size = 16;
  dense.resources.snode_ids = {20, 21};
  data.snode_tree_resources = {sparse, dense};
  data.kernel_metadata[0] = {2, {0}};
  auto &task = data.kernels[0].tasks_attribs[0];
  task.sparse_list_snode_id = 11;
  task.sparse_list_parent_snode_id = 10;
  task.buffer_binds.push_back(
      {{spirv::TaskAttributes::BufferType::NodeAllocatorPool, 11}, 0});
  const auto valid = liong::json::serialize(data);
  dir.files["metadata.json"] = liong::json::print(valid);
  EXPECT_FALSE(dir.load()->is_corrupted());
  auto rejects = [&](auto mutate) {
    auto json = valid;
    mutate(json);
    dir.files["metadata.json"] = liong::json::print(json);
    EXPECT_TRUE(dir.load()->is_corrupted());
  };
  using liong::json::JsonValue;
  rejects([](auto &j) { j["metadata_version"] = JsonValue(5); });
  rejects([](auto &j) { j.obj.inner.erase("snode_tree_resources"); });
  rejects([](auto &j) { j["snode_tree_resources"].arr.inner.pop_back(); });
  rejects([](auto &j) {
    j["snode_tree_resources"][size_t(1)]["producer_tree_id"] = JsonValue(17);
  });
  rejects([](auto &j) {
    j["snode_tree_resources"][size_t(0)]["root_size"] = JsonValue(60);
  });
  rejects([](auto &j) {
    j["kernels"][size_t(0)]["tasks_attribs"][size_t(0)]
     ["sparse_list_snode_id"] = JsonValue(99);
  });
  rejects([](auto &j) {
    j["kernel_metadata"][size_t(0)]["used_snode_tree_ids"][size_t(0)] =
        JsonValue(1);
  });
  rejects([](auto &j) {
    j["kernels"][size_t(0)]["tasks_attribs"][size_t(0)]["buffer_binds"]
     [size_t(0)]["buffer"]["root_id"][size_t(0)] = JsonValue(10);
  });
}

TEST(GfxAotValidation, SparseAndPackedStorageCannotExposePlainRootViews) {
  MemoryAotDir dir;
  gfx::TaichiAotData data;
  data.metadata_version = 6;
  data.root_buffer_size = 16;
  data.root_buffer_sizes = {16};
  gfx::AotSNodeTreeResources tree;
  tree.producer_tree_id = 17;
  tree.resources.root_size = 16;
  tree.resources.snode_ids = {10, 11};
  data.snode_tree_resources = {tree};
  dir.files["root_storage.json"] = R"({"version":2,"views":{"values":{
    "tree_id":0,"byte_offset":0,"dtype":"f32","shape":[4],"element_shape":[],
    "index_strides_bytes":[4],"element_strides_bytes":[]}}})";
  auto update = [&] {
    dir.files["metadata.json"] =
        liong::json::print(liong::json::serialize(data));
    return dir.load()->is_corrupted();
  };
  EXPECT_FALSE(update());
  for (auto kind : {gfx::AotSNodeTreeResources::StorageKind::PackedDense,
                    gfx::AotSNodeTreeResources::StorageKind::Sparse}) {
    data.snode_tree_resources[0].storage_kind = kind;
    EXPECT_TRUE(update());
  }
  dir.files.erase("root_storage.json");
  EXPECT_FALSE(update());
  data.initial_root_data = {{0, 16, std::string(64, 'a')}};
  EXPECT_TRUE(update());  // Reject before attempting to read a sparse snapshot.
}

}  // namespace
}  // namespace taichi::lang
