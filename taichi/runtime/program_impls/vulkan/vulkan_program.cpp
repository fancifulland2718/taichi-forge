#include "taichi/runtime/program_impls/vulkan/vulkan_program.h"

#include <utility>

#include "taichi/analysis/offline_cache_util.h"
#include "taichi/aot/graph_data.h"
#include "taichi/codegen/spirv/kernel_compiler.h"
#include "taichi/codegen/spirv/compiled_kernel_data.h"
#include "taichi/runtime/gfx/aot_module_builder_impl.h"
#include "taichi/runtime/gfx/kernel_launcher.h"
#include "taichi/runtime/gfx/snode_tree_manager.h"
#include "taichi/runtime/gfx/aot_module_loader_impl.h"
#include "taichi/util/offline_cache.h"
#include "taichi/rhi/common/host_memory_pool.h"

#include "taichi/rhi/common/window_system.h"

using namespace taichi::lang::vulkan;

namespace taichi::lang {

namespace {
#ifndef ANDROID
class GlfwProbeWindow {
 public:
  GlfwProbeWindow() : context_acquired_(window_system::glfw_context_acquire()) {
    if (!context_acquired_) {
      return;
    }
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    window_ = glfwCreateWindow(1, 1, "Dummy Window", nullptr, nullptr);
    glfwDefaultWindowHints();
  }

  ~GlfwProbeWindow() {
    if (window_ != nullptr) {
      glfwDestroyWindow(window_);
    }
    if (context_acquired_) {
      window_system::glfw_context_release();
    }
  }

  bool take_context() {
    return std::exchange(context_acquired_, false);
  }

  GLFWwindow *get() const {
    return window_;
  }

 private:
  bool context_acquired_{false};
  GLFWwindow *window_{nullptr};
};
#endif

std::vector<std::string> get_required_instance_extensions() {
#ifdef ANDROID
  std::vector<std::string> extensions;

  extensions.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
  extensions.push_back(VK_KHR_ANDROID_SURFACE_EXTENSION_NAME);
  extensions.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);

  return extensions;
#else
  std::vector<std::string> extensions;

  uint32_t glfw_ext_count = 0;
  const char **glfw_extensions;
  glfw_extensions = glfwGetRequiredInstanceExtensions(&glfw_ext_count);

  for (int i = 0; i < glfw_ext_count; ++i) {
    extensions.push_back(glfw_extensions[i]);
  }
  // VulkanDeviceCreator will check that these are supported
  extensions.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
#if TI_WITH_CUDA
  // so that we can do cuda-vk interop
  extensions.push_back(VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME);
  extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
#endif  // TI_WITH_CUDA
  return extensions;
#endif
}

std::vector<std::string> get_required_device_extensions() {
  static std::vector<std::string> extensions{
      VK_KHR_SWAPCHAIN_EXTENSION_NAME,
#if TI_WITH_CUDA
      // so that we can do cuda-vk interop
      VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
#ifdef _WIN64
      VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
#else
      VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
#endif
#endif  // TI_WITH_CUDA
  };

  return extensions;
}

}  // namespace

VulkanProgramImpl::VulkanProgramImpl(CompileConfig &config)
    : GfxProgramImpl(config) {
}

void VulkanProgramImpl::materialize_runtime(KernelProfilerBase *profiler,
                                            uint64 **result_buffer_ptr) {
  *result_buffer_ptr = (uint64 *)HostMemoryPool::get_instance().allocate(
      sizeof(uint64) * taichi_result_buffer_entries, 8);

// Android is meant to be embedded in other application only so the creation of
// the device and other states is left to the caller/host.
// The following code is only used when Taichi is running on its own.
#ifndef ANDROID
  GlfwProbeWindow glfw_probe;
  GLFWwindow *glfw_window = glfw_probe.get();
  if (glfw_window != nullptr && glfwVulkanSupported() != GLFW_TRUE) {
    TI_WARN("GLFW reports no Vulkan support");
  }
#endif

  VulkanDeviceCreator::Params evd_params;
  if (config->vk_api_version.empty()) {
    // Don't assign the API version by default. Otherwise we have to provide all
    // the extensions to be enabled. `VulkanDeviceCreator` would automatically
    // select a usable version for us.
    evd_params.api_version = std::nullopt;
  } else {
    size_t idot1 = config->vk_api_version.find('.');
    size_t idot2 = config->vk_api_version.find('.', idot1 + 1);
    int32_t major = std::atoll(config->vk_api_version.c_str());
    int32_t minor = std::atoll(config->vk_api_version.c_str() + idot1 + 1);
    int32_t patch = std::atoll(config->vk_api_version.c_str() + idot2 + 1);
    evd_params.api_version = VK_MAKE_API_VERSION(0, major, minor, patch);
  }

  if (config->debug) {
    TI_WARN("Enabling vulkan validation layer in debug mode");
    evd_params.enable_validation_layer = true;
  }
#if !defined(ANDROID)
  if (glfw_window) {
    // then we should be able to create a device with graphics abilities
    evd_params.additional_instance_extensions =
        get_required_instance_extensions();
    evd_params.additional_device_extensions = get_required_device_extensions();
    evd_params.is_for_ui = true;
    evd_params.surface_creator = [&](VkInstance instance) -> VkSurfaceKHR {
      VkSurfaceKHR surface = VK_NULL_HANDLE;
      TI_TRACE("before glfwCreateWindowSurface {} {}", (void *)glfw_window,
               (void *)instance);
      uint status = VK_SUCCESS;
      if ((status = glfwCreateWindowSurface(instance, glfw_window, nullptr,
                                            &surface)) != VK_SUCCESS) {
        TI_ERROR("Failed to create window surface! err: {}", status);
        throw std::runtime_error("failed to create window surface!");
      }
      return surface;
    };
  }
#endif

  embedded_device_ = std::make_unique<VulkanDeviceCreator>(evd_params);
#if defined(__linux__) && !defined(ANDROID)
  // The Vulkan WSI can cache extension negotiation by XCB connection.
  // Keep the probe's display alive until device teardown. Reopening it at
  // the same address can skip XFixes negotiation on the new connection.
  // The temporary window itself still dies at the end of this function.
  if (glfw_window && !owns_glfw_context_) {
    owns_glfw_context_ = glfw_probe.take_context();
  }
#endif
  const auto &device_hints = embedded_device_->device()->vk_caps();
  config->gpu_compute_unit_count = device_hints.compute_unit_count;
  config->gpu_subgroup_size = device_hints.subgroup_size;
  if (config->vulkan_dispatch_cache) {
    embedded_device_->device()->set_descriptor_set_cache_enabled(true);
    embedded_device_->device()->set_descriptor_set_cache_options(
        config->vulkan_dispatch_cache_size, config->vulkan_descriptor_cache_lru);
  }

  gfx::GfxRuntime::Params params;
  params.device = embedded_device_->device();
  params.profiler = profiler;
  params.listgen_dynamic_size = config->vulkan_listgen_dynamic_size;
  params.listgen_buffer_MB = config->vulkan_listgen_buffer_MB;
  params.dispatch_cache = config->vulkan_dispatch_cache;
  params.listgen_reuse = config->vulkan_listgen_reuse;
  params.listgen_reuse_adaptive = config->vulkan_listgen_reuse_adaptive;
  // VS-2.3/G-1.1: descriptor cache benefits from stable args/ret buffer
  // handles. With precise fence-token recycling, enabling the ctx ring as a
  // dispatch-cache implementation detail avoids the old wait_idle() stall and
  // fixes multi-task orthogonal regressions. The public gfx_ctx_buffer_ring
  // flag still allows using the ring without dispatch cache.
  params.ctx_buffer_ring = config->gfx_ctx_buffer_ring ||
                           config->vulkan_dispatch_cache;
  params.ctx_buffer_ring_size = config->gfx_ctx_buffer_ring_size;
  params.cmdlist_lazy_submit = config->gfx_cmdlist_lazy_submit;
  params.cmdlist_max_dispatches = config->gfx_cmdlist_max_dispatches;
  params.debug = config->debug;
  params.random_seed = static_cast<uint32_t>(config->random_seed);
  runtime_ = std::make_unique<gfx::GfxRuntime>(std::move(params));
  embedded_device_->device()->set_default_pipeline_cache(
      runtime_->get_backend_cache());
  snode_tree_mgr_ = std::make_unique<gfx::SNodeTreeManager>(runtime_.get());
}

void VulkanProgramImpl::enqueue_compute_op_lambda(
    std::function<void(Device *device, CommandList *cmdlist)> op,
    const std::vector<ComputeOpImageRef> &image_refs) {
  runtime_->enqueue_compute_op_lambda(op, image_refs);
}

StreamSemaphore VulkanProgramImpl::enqueue_graphics_op_lambda(
    std::function<void(GraphicsDevice *device, CommandList *cmdlist)> op,
    const std::vector<ComputeOpImageRef> &image_refs,
    const std::vector<std::uint64_t> &replay_key) {
  return runtime_->enqueue_graphics_op_lambda(std::move(op), image_refs,
                                              replay_key);
}

void VulkanProgramImpl::invalidate_graphics_command_replay() {
  if (runtime_)
    runtime_->invalidate_graphics_command_replay();
}

std::unordered_map<std::string, std::uint64_t>
VulkanProgramImpl::debug_graphics_command_replay_stats() const {
  return runtime_->debug_graphics_command_replay_stats();
}

void VulkanProgramImpl::finalize() {
  GfxProgramImpl::finalize();
  if (embedded_device_ && embedded_device_->device()->graphics_quarantined()) {
    // Window deliberately retained the unproven graphics closure. Its VMA
    // blocks, device and instance must remain together until process exit.
    owns_glfw_context_ = false;  // Retain the display with the quarantined device.
    (void)embedded_device_.release();
    return;
  }
  embedded_device_.reset();
  if (std::exchange(owns_glfw_context_, false)) {
    window_system::glfw_context_release();
  }
}

VulkanProgramImpl::~VulkanProgramImpl() {
  VulkanProgramImpl::finalize();
}

}  // namespace taichi::lang
