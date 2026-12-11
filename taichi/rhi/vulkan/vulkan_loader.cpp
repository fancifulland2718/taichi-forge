#include "taichi/rhi/vulkan/vulkan_common.h"
#include "taichi/rhi/device.h"

#include "taichi/rhi/vulkan/vulkan_loader.h"
#include "taichi/rhi/vulkan/vulkan_api.h"

#ifdef __APPLE__
// For `runtime_lib_dir()`
#include "taichi/util/lang_util.h"
#endif

namespace taichi::lang {
namespace vulkan {

VulkanLoader::VulkanLoader() {
}

namespace {
bool probe_compute_device(std::string &reason) {
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "Checking Vulkan Device";
  app.apiVersion = VK_API_VERSION_1_0;
  VkInstanceCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  info.pApplicationInfo = &app;
  VkInstance instance = VK_NULL_HANDLE;
  auto res = vkCreateInstance(&info, kNoVkAllocCallbacks, &instance);
  if (res != VK_SUCCESS)
    throw vkapi::result_error(res, "vkCreateInstance",
                              "probing Vulkan availability");

  // A probe must not publish a temporary instance's function pointers.
  VolkInstanceTable vk{};
  volkLoadInstanceTable(&vk, instance);
  const auto destroy = [&](VkInstance handle) {
    vk.vkDestroyInstance(handle, kNoVkAllocCallbacks);
  };
  std::unique_ptr<VkInstance_T, decltype(destroy)> owner(instance, destroy);
  std::vector<VkPhysicalDevice> devices;
  uint32_t count;
  do {
    count = 0;
    res = vk.vkEnumeratePhysicalDevices(instance, &count, nullptr);
    if (res != VK_SUCCESS || !count)
      break;
    devices.resize(count);
    res = vk.vkEnumeratePhysicalDevices(instance, &count, devices.data());
  } while (res == VK_INCOMPLETE);
  if (res != VK_SUCCESS)
    throw vkapi::result_error(res, "vkEnumeratePhysicalDevices",
                              "probing Vulkan availability");
  devices.resize(count);
  for (auto device : devices) {
    uint32_t families = 0;
    vk.vkGetPhysicalDeviceQueueFamilyProperties(device, &families, nullptr);
    std::vector<VkQueueFamilyProperties> queues(families);
    vk.vkGetPhysicalDeviceQueueFamilyProperties(device, &families,
                                                queues.data());
    for (uint32_t i = 0; i < families; ++i)
      if (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
        return true;
  }
  reason = devices.empty() ? "No Vulkan physical devices were enumerated"
                           : "No Vulkan device has a compute queue family";
  return false;
}
}  // namespace

bool VulkanLoader::check_vulkan_device() {
  try {
    std::string reason;
    if (probe_compute_device(reason))
      return true;
    RHI_LOG_ERROR(reason);
  } catch (const BackendRuntimeError &error) {
    RHI_LOG_ERROR(error.what());
  }
  return false;
}

bool VulkanLoader::init(PFN_vkGetInstanceProcAddr get_proc_addr) {
  try {
    init_checked(get_proc_addr);
    return true;
  } catch (const std::exception &failure) {
    RHI_LOG_ERROR(failure.what());
    return false;
  }
}

void VulkanLoader::init_checked(PFN_vkGetInstanceProcAddr get_proc_addr) {
  std::call_once(init_flag_, [&]() {
    if (get_proc_addr) {
      volkInitializeCustom(get_proc_addr);
      initialized_ = true;
      return;
    }
#if defined(__APPLE__)
    vulkan_rt_ = std::make_unique<DynamicLoader>(runtime_lib_dir() +
                                                 "/libMoltenVK.dylib");
    auto resolve = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        vulkan_rt_->load_function("vkGetInstanceProcAddr"));
    if (!resolve)
      throw std::runtime_error("MoltenVK has no vkGetInstanceProcAddr");
    volkInitializeCustom(resolve);
#else
    const VkResult result = volkInitialize();
    if (result != VK_SUCCESS) {
      failure_reason_ = vkapi::result_error(result, "volkInitialize", "loading the Vulkan driver").what();
      return;
    }
#endif
    // An enumeration/instance failure escapes call_once, so a later explicit
    // device creation can retry. A successful probe with no device is stable.
    initialized_ = probe_compute_device(failure_reason_);
    if (const char *id = std::getenv("TI_VISIBLE_DEVICE"))
      set_vulkan_visible_device(id);
  });
  if (!initialized_)
    throw std::runtime_error(failure_reason_);
}

void VulkanLoader::load_instance(VkInstance instance) {
  vulkan_instance_ = instance;
  volkLoadInstanceOnly(instance);
}

PFN_vkVoidFunction VulkanLoader::load_function(const char *name) {
  auto result =
      vkGetInstanceProcAddr(VulkanLoader::instance().vulkan_instance_, name);
  if (result == nullptr) {
    char msg_buf[256];
    snprintf(msg_buf, sizeof(msg_buf), "Failed to load vulkan function %s",
             name);
    RHI_LOG_ERROR(msg_buf);
  }
  return result;
}

bool is_vulkan_api_available() {
  return VulkanLoader::instance().init();
}

void set_vulkan_visible_device(std::string id) {
  VulkanLoader::instance().visible_device_id = id;
}

}  // namespace vulkan
}  // namespace taichi::lang
