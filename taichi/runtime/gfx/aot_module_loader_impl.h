#pragma once

#include <any>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "taichi/runtime/gfx/aot_utils.h"
#include "taichi/runtime/gfx/runtime.h"
#include "taichi/runtime/gfx/aot_module_builder_impl.h"
#include "taichi/runtime/gfx/aot_graph_data.h"
#include "taichi/codegen/spirv/kernel_utils.h"
#include "taichi/aot/module_builder.h"
#include "taichi/aot/module_loader.h"
#include "taichi/common/virtual_dir.h"
#ifdef TI_WITH_VULKAN
#include "taichi/rhi/vulkan/shader_specialization.h"
#endif

namespace taichi::lang {
namespace gfx {

#ifdef TI_WITH_VULKAN
size_t specialize_task_arguments(
    GfxRuntime::RegisterParams &params,
    const std::vector<vulkan::ShaderArgumentConstant> &values,
    size_t max_workers,
    bool layout_words_only = false,
    std::set<uint32_t> *read_offsets = nullptr);
#endif

struct TI_DLL_EXPORT AotModuleParams {
  std::string module_path{};
  const io::VirtualDir *dir{nullptr};
  // Owned sources support deferred shader reads. The legacy borrowed `dir`
  // path remains eager, so its lifetime need only cover module construction.
  std::shared_ptr<const io::VirtualDir> source;
  GfxRuntime *runtime{nullptr};

  AotModuleParams() = default;

  [[deprecated]] AotModuleParams(const std::string &path, GfxRuntime *rt)
      : module_path(path), runtime(rt) {
  }
  AotModuleParams(const io::VirtualDir *dir, GfxRuntime *rt)
      : dir(dir), runtime(rt) {
  }
};

TI_DLL_EXPORT std::unique_ptr<aot::Module> make_aot_module(
    std::any mod_params,
    Arch device_api_backend);

// Called after capability admission and before looking up any kernel/Graph.
// The module then owns independent roots and its execution registrations.
TI_DLL_EXPORT void allocate_aot_root_buffers(aot::Module *module);

// The borrowing Program supplies its worker limit before publishing the module.
void set_aot_prepare_compile_threads(aot::Module &module, int threads);

// Empty, private state reconstructed from the loaded module's validated tree
// recipes. Kernel views retain its executable pipelines and have immutable
// instance-local resource bindings; they never rewrite module bindings.
// The Runtime must outlive the module and all its instances. Retirement uses
// the Runtime's existing cold synchronized resource release.
class TI_DLL_EXPORT AotSNodeInstance {
 public:
  virtual ~AotSNodeInstance() = default;
  virtual KernelImpl *get_kernel(const std::string &name) const = 0;
  // Artifact-local tree -> runtime tree; -1 for trees outside the closure.
  virtual const std::vector<int> &root_bindings() const = 0;
};

TI_DLL_EXPORT std::unique_ptr<AotSNodeInstance> make_aot_snode_instance(
    std::shared_ptr<aot::Module> code,
    const std::vector<std::string> &entries);
TI_DLL_EXPORT std::unique_ptr<AotSNodeInstance> make_aot_snode_instance(
    std::shared_ptr<aot::Module> code);

// Bind instance trees by their field accessors and materialize kernel views
// only when requested by the owning package instance.
TI_DLL_EXPORT std::unique_ptr<aot::Module> bind_aot_snode_module(
    std::shared_ptr<aot::Module> code,
    const std::vector<std::string> &accessors,
    const std::map<std::string, std::vector<uint32_t>> &shapes = {});

TI_DLL_EXPORT std::string fixed_snode_plan_layouts(
    aot::Module *module, const std::vector<std::string> &entries);

}  // namespace gfx
}  // namespace taichi::lang
