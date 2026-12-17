#include "taichi/rhi/vulkan/vulkan_device_creator.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "taichi/rhi/vulkan/vulkan_common.h"
#include "taichi/rhi/vulkan/vulkan_loader.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/common/utils.h"
#include "taichi/util/environ_config.h"

namespace taichi::lang {
namespace vulkan {

namespace {

constexpr uint32_t kNvidiaVendorId = 0x10de;

const std::vector<const char *> kValidationLayers = {
    "VK_LAYER_KHRONOS_validation",
};

bool check_validation_layer_support() {
  uint32_t layer_count;
  vkEnumerateInstanceLayerProperties(&layer_count, nullptr);

  std::vector<VkLayerProperties> available_layers(layer_count);
  vkEnumerateInstanceLayerProperties(&layer_count, available_layers.data());

  std::unordered_set<std::string> available_layer_names;
  for (const auto &layer_props : available_layers) {
    available_layer_names.insert(layer_props.layerName);
  }
  for (const char *name : kValidationLayers) {
    if (available_layer_names.count(std::string(name)) == 0) {
      return false;
    }
  }
  return true;
}

static const std::unordered_set<std::string> ignored_messages = {
    "UNASSIGNED-DEBUG-PRINTF",
    "VUID_Undefined",
    // (penguinliong): Attempting to map a non-host-visible piece of memory.
    // `VulkanDevice::map()` returns `RhiResult::invalid_usage` in this case.
    "VUID-vkMapMemory-memory-00682",
};

[[maybe_unused]] bool vk_ignore_validation_warning(
    const std::string &msg_name) {
  if (ignored_messages.count(msg_name) > 0) {
    return true;
  }

  return false;
}

VKAPI_ATTR VkBool32 VKAPI_CALL
vk_debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT message_severity,
                  VkDebugUtilsMessageTypeFlagsEXT message_type,
                  const VkDebugUtilsMessengerCallbackDataEXT *p_callback_data,
                  void *p_user_data) {
  if (message_type == VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT &&
      message_severity == VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT &&
      strstr(p_callback_data->pMessage, "DEBUG-PRINTF") != nullptr) {
    // Message format is "BLABLA | MessageID=xxxxx | <DEBUG_PRINT_MSG>"
    std::string msg(p_callback_data->pMessage);
    auto const pos = msg.find_last_of("|");
    std::cout << msg.substr(pos + 2);
  }

  if (message_severity > VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
    char msg_buf[4096];
    snprintf(msg_buf, sizeof(msg_buf), "Vulkan validation layer: %d, %s",
             message_type, p_callback_data->pMessage);

    if (is_ci()) {
      auto msg_name = std::string(p_callback_data->pMessageIdName);
      if (!vk_ignore_validation_warning(msg_name))
        TI_ERROR("{}", msg_buf);
    } else {
      RHI_LOG_ERROR(msg_buf);
    }
  }

  return VK_FALSE;
}

void populate_debug_messenger_create_info(
    VkDebugUtilsMessengerCreateInfoEXT *create_info) {
  *create_info = {};
  create_info->sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
  create_info->messageSeverity =
      VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
      VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
      VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
      VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  create_info->messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
  create_info->pfnUserCallback = vk_debug_callback;
  create_info->pUserData = nullptr;
}

VkResult create_debug_utils_messenger_ext(
    VkInstance instance,
    const VkDebugUtilsMessengerCreateInfoEXT *p_create_info,
    const VkAllocationCallbacks *p_allocator,
    VkDebugUtilsMessengerEXT *p_debug_messenger) {
  auto func = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
      instance, "vkCreateDebugUtilsMessengerEXT");
  if (func != nullptr) {
    return func(instance, p_create_info, p_allocator, p_debug_messenger);
  } else {
    return VK_ERROR_EXTENSION_NOT_PRESENT;
  }
}

void destroy_debug_utils_messenger_ext(
    VkInstance instance,
    VkDebugUtilsMessengerEXT debug_messenger,
    const VkAllocationCallbacks *p_allocator) {
  auto func = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
      instance, "vkDestroyDebugUtilsMessengerEXT");
  if (func != nullptr) {
    func(instance, debug_messenger, p_allocator);
  }
}

std::vector<const char *> get_required_extensions(bool enable_validation) {
  std::vector<const char *> extensions;
  if (enable_validation) {
    extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
  }
  return extensions;
}

VulkanQueueFamilyIndices find_queue_families(VkPhysicalDevice device,
                                             VkSurfaceKHR surface) {
  VulkanQueueFamilyIndices indices;

  uint32_t queue_family_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(device, &queue_family_count,
                                           nullptr);
  std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
  vkGetPhysicalDeviceQueueFamilyProperties(device, &queue_family_count,
                                           queue_families.data());
  // TODO: What the heck is this?
  constexpr VkQueueFlags kFlagMask =
      (~(VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT));

  // first try and find a queue that has just the compute bit set
  for (int i = 0; i < (int)queue_family_count; ++i) {
    const VkQueueFlags masked_flags = kFlagMask & queue_families[i].queueFlags;
    if ((masked_flags & VK_QUEUE_COMPUTE_BIT) &&
        !(masked_flags & VK_QUEUE_GRAPHICS_BIT)) {
      indices.compute_family = i;
    }
    if (masked_flags & VK_QUEUE_GRAPHICS_BIT) {
      indices.graphics_family = i;
    }

    if (surface != VK_NULL_HANDLE) {
      VkBool32 present_support = false;
      vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface,
                                           &present_support);
      char msg_buf[128];
      RHI_DEBUG_SNPRINTF(msg_buf, sizeof(msg_buf),
                         "Queue %d %s support for presenting", i,
                         present_support ? "has" : "does NOT have");
      RHI_LOG_DEBUG(msg_buf);

      if (present_support) {
        indices.present_family = i;
      }
    }

    if (indices.is_complete() && indices.is_complete_for_ui()) {
      char msg_buf[128];
      RHI_DEBUG_SNPRINTF(msg_buf, sizeof(msg_buf),
                         "Found async compute queue %d, graphics queue %d",
                         indices.compute_family.value(),
                         indices.graphics_family.value());
      RHI_LOG_DEBUG(msg_buf);
      return indices;
    }
  }

  // lastly get any queue that will work
  for (int i = 0; i < (int)queue_family_count; ++i) {
    const VkQueueFlags masked_flags = kFlagMask & queue_families[i].queueFlags;
    if (masked_flags & VK_QUEUE_COMPUTE_BIT) {
      indices.compute_family = i;
    }
    if (indices.is_complete()) {
      return indices;
    }
  }
  return indices;
}

bool supports_required_queues(VkPhysicalDevice device, VkSurfaceKHR surface) {
  const auto indices = find_queue_families(device, surface);
  return indices.is_complete() &&
         (surface == VK_NULL_HANDLE || indices.is_complete_for_ui());
}

auto device_preference(VkPhysicalDevice device) {
  VkPhysicalDeviceProperties properties{};
  vkGetPhysicalDeviceProperties(device, &properties);
  VkPhysicalDeviceMemoryProperties memory{};
  vkGetPhysicalDeviceMemoryProperties(device, &memory);
  VkDeviceSize largest_local_heap = 0;
  for (uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
    if (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      largest_local_heap =
          std::max(largest_local_heap, memory.memoryHeaps[i].size);
    }
  }
  return std::make_tuple(
      properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
      properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
      properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU, largest_local_heap,
      properties.apiVersion);
}

}  // namespace

bool detail::masked_nvidia_ray_driver(VkDriverId driver,
                                      const char *mask,
                                      uint32_t nvidia_device_count) {
  if (driver != VK_DRIVER_ID_NVIDIA_PROPRIETARY || !mask)
    return false;
  if (!*mask)
    return true;

  // A later invalid ordinal leaves earlier devices visible. Use the adapter
  // count as a bound only, without mapping Vulkan indices to CUDA ordinals.
  // GPU and MIG identifiers are opaque to the Vulkan backend.
  const char *end = mask + std::strcspn(mask, ",");
  int first = 0;
  const auto parsed = std::from_chars(mask, end, first);
  if (parsed.ptr == end && parsed.ec == std::errc::result_out_of_range)
    return true;
  return parsed.ec == std::errc{} && parsed.ptr == end &&
         (first < 0 || static_cast<uint32_t>(first) >= nvidia_device_count);
}

uint32_t detail::select_instance_api_version(uint32_t requested_api_version,
                                             uint32_t loader_api_version) {
  return std::min(requested_api_version, loader_api_version);
}

bool detail::uses_core_physical_device_features2(
    uint32_t instance_api_version) {
  return instance_api_version >= VK_API_VERSION_1_1;
}

bool detail::supports_physical_device_features2(uint32_t instance_api_version,
                                                bool has_extension) {
  // VK_KHR_get_physical_device_properties2 was promoted to Vulkan 1.1.
  return detail::uses_core_physical_device_features2(instance_api_version) ||
         has_extension;
}

bool detail::supports_8bit_storage(uint32_t device_api_version,
                                   bool has_extension) {
  // VK_KHR_8bit_storage was promoted to Vulkan 1.2, not Vulkan 1.1.
  return device_api_version >= VK_API_VERSION_1_2 || has_extension;
}

bool detail::supports_shader_atomic_int64(uint32_t device_api_version,
                                          bool has_extension) {
  // VK_KHR_shader_atomic_int64 was promoted to Vulkan 1.2.
  return device_api_version >= VK_API_VERSION_1_2 || has_extension;
}

void *detail::fold_vulkan12_feature_chain(
    void *chain,
    VkPhysicalDeviceVulkan12Features &features) {
  auto *head = static_cast<VkBaseOutStructure *>(chain);
  auto **link = &head;
  while (auto *node = *link) {
    switch (node->sType) {
#define COPY_FEATURE(member) features.member = source.member
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: {
        const auto &source =
            *reinterpret_cast<VkPhysicalDevice8BitStorageFeatures *>(node);
        COPY_FEATURE(storageBuffer8BitAccess);
        COPY_FEATURE(uniformAndStorageBuffer8BitAccess);
        COPY_FEATURE(storagePushConstant8);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES: {
        const auto &source =
            *reinterpret_cast<VkPhysicalDeviceShaderAtomicInt64Features *>(
                node);
        COPY_FEATURE(shaderBufferInt64Atomics);
        COPY_FEATURE(shaderSharedInt64Atomics);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
        const auto &source =
            *reinterpret_cast<VkPhysicalDeviceShaderFloat16Int8Features *>(
                node);
        COPY_FEATURE(shaderFloat16);
        COPY_FEATURE(shaderInt8);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: {
        const auto &source =
            *reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures *>(
                node);
        COPY_FEATURE(bufferDeviceAddress);
        COPY_FEATURE(bufferDeviceAddressCaptureReplay);
        COPY_FEATURE(bufferDeviceAddressMultiDevice);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: {
        const auto &source =
            *reinterpret_cast<VkPhysicalDeviceDescriptorIndexingFeatures *>(
                node);
        COPY_FEATURE(shaderInputAttachmentArrayDynamicIndexing);
        COPY_FEATURE(shaderUniformTexelBufferArrayDynamicIndexing);
        COPY_FEATURE(shaderStorageTexelBufferArrayDynamicIndexing);
        COPY_FEATURE(shaderUniformBufferArrayNonUniformIndexing);
        COPY_FEATURE(shaderSampledImageArrayNonUniformIndexing);
        COPY_FEATURE(shaderStorageBufferArrayNonUniformIndexing);
        COPY_FEATURE(shaderStorageImageArrayNonUniformIndexing);
        COPY_FEATURE(shaderInputAttachmentArrayNonUniformIndexing);
        COPY_FEATURE(shaderUniformTexelBufferArrayNonUniformIndexing);
        COPY_FEATURE(shaderStorageTexelBufferArrayNonUniformIndexing);
        COPY_FEATURE(descriptorBindingUniformBufferUpdateAfterBind);
        COPY_FEATURE(descriptorBindingSampledImageUpdateAfterBind);
        COPY_FEATURE(descriptorBindingStorageImageUpdateAfterBind);
        COPY_FEATURE(descriptorBindingStorageBufferUpdateAfterBind);
        COPY_FEATURE(descriptorBindingUniformTexelBufferUpdateAfterBind);
        COPY_FEATURE(descriptorBindingStorageTexelBufferUpdateAfterBind);
        COPY_FEATURE(descriptorBindingUpdateUnusedWhilePending);
        COPY_FEATURE(descriptorBindingPartiallyBound);
        COPY_FEATURE(descriptorBindingVariableDescriptorCount);
        COPY_FEATURE(runtimeDescriptorArray);
        break;
      }
#undef COPY_FEATURE
      default:
        link = &node->pNext;
        continue;
    }
    *link = node->pNext;
  }
  features.pNext = head;
  return &features;
}

void detail::record_shader_atomic_float2_capabilities(
    DeviceCapabilityConfig &caps,
    const VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT &features) {
  if (features.shaderBufferFloat16AtomicAdd) {
    caps.set(DeviceCapability::spirv_has_atomic_float16_add, true);
  }
  if (features.shaderBufferFloat16AtomicMinMax) {
    caps.set(DeviceCapability::spirv_has_atomic_float16_minmax, true);
  }
  if (features.shaderBufferFloat16Atomics) {
    caps.set(DeviceCapability::spirv_has_atomic_float16, true);
  }
  if (features.shaderBufferFloat32AtomicMinMax) {
    caps.set(DeviceCapability::spirv_has_atomic_float_minmax, true);
  }
  if (features.shaderBufferFloat64AtomicMinMax) {
    caps.set(DeviceCapability::spirv_has_atomic_float64_minmax, true);
  }
  caps.set(DeviceCapability::spirv_has_shared_atomic_float16_add,
           features.shaderSharedFloat16AtomicAdd);
  caps.set(DeviceCapability::spirv_has_shared_atomic_float16_minmax,
           features.shaderSharedFloat16AtomicMinMax);
  caps.set(DeviceCapability::spirv_has_shared_atomic_float_minmax,
           features.shaderSharedFloat32AtomicMinMax);
  caps.set(DeviceCapability::spirv_has_shared_atomic_float64_minmax,
           features.shaderSharedFloat64AtomicMinMax);
}

VulkanDeviceCreator::VulkanDeviceCreator(
    const VulkanDeviceCreator::Params &params)
    : params_(params) {
  VulkanLoader::instance().init_checked();
  std::lock_guard<std::mutex> creation_lock(
      VulkanLoader::instance().creation_mutex());

  ti_device_ = std::make_unique<VulkanDevice>();
  uint32_t vk_api_version;
  bool manual_create;
  if (params_.api_version.has_value()) {
    // The version client specified to use
    //
    // If the user provided an API version then the device creation process is
    // totally directed by the information provided externally.
    vk_api_version = params_.api_version.value();
    manual_create = true;
  } else {
    // The highest version designed to use
    vk_api_version = VulkanEnvSettings::k_api_version();
    manual_create = false;
  }

  VkSurfaceKHR test_surface = VK_NULL_HANDLE;
  try {
    create_instance(vk_api_version, manual_create);
    setup_debug_messenger();
    if (params_.is_for_ui) {
      test_surface = params_.surface_creator(instance_);
      if (!test_surface)
        throw std::runtime_error(
            "Vulkan window surface creation returned a null handle");
    }
    pick_physical_device(test_surface, params.device_index);
    create_logical_device(manual_create);

    {
      VulkanDevice::Params params;
      params.instance = instance_;
      params.physical_device = physical_device_;
      params.device = device_;
      params.compute_queue = compute_queue_;
      params.additional_compute_queues = std::move(additional_compute_queues_);
      params.additional_graphics_queues =
          std::move(additional_graphics_queues_);
      params.timeline_semaphore = ti_device_->vk_caps().timeline_semaphore;
      params.compute_queue_family_index =
          queue_family_indices_.compute_family.value();
      params.graphics_queue = graphics_queue_;
      params.graphics_queue_family_index =
          queue_family_indices_.graphics_family.value();
      ti_device_->init_vulkan_structs(params);
    }

  } catch (...) {
    if (test_surface)
      vkDestroySurfaceKHR(instance_, test_surface, kNoVkAllocCallbacks);
    destroy();
    throw;
  }
  if (params_.is_for_ui) {
    vkDestroySurfaceKHR(instance_, test_surface, kNoVkAllocCallbacks);
  }
}

VulkanDeviceCreator::~VulkanDeviceCreator() {
  destroy();
}

void VulkanDeviceCreator::destroy() noexcept {
  const auto dispatch = ti_device_->vk_device();
  ti_device_.reset();
  if (!instance_)
    return;
  if (debug_messenger_)
    destroy_debug_utils_messenger_ext(instance_, debug_messenger_,
                                      kNoVkAllocCallbacks);
  // Initialization may have acquired native handles before installing the
  // per-device dispatch table. Resolve teardown on the owning instance.
  if (device_) {
    const auto destroy_device =
        dispatch ? dispatch.functions().vkDestroyDevice
                 : reinterpret_cast<PFN_vkDestroyDevice>(
                       vkGetDeviceProcAddr(device_, "vkDestroyDevice"));
    destroy_device(device_, kNoVkAllocCallbacks);
  }
  const auto destroy_instance =
      dispatch ? dispatch.instance_functions().vkDestroyInstance
               : reinterpret_cast<PFN_vkDestroyInstance>(
                     vkGetInstanceProcAddr(instance_, "vkDestroyInstance"));
  destroy_instance(instance_, kNoVkAllocCallbacks);
}

void VulkanDeviceCreator::create_instance(uint32_t vk_api_version,
                                          bool manual_create) {
  VkApplicationInfo app_info{};
  app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app_info.pApplicationName = "Taichi Vulkan Backend";
  app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
  app_info.pEngineName = "No Engine";
  app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
  uint32_t loader_api_version = VK_API_VERSION_1_0;
  if (vkEnumerateInstanceVersion != nullptr &&
      vkEnumerateInstanceVersion(&loader_api_version) != VK_SUCCESS) {
    loader_api_version = VK_API_VERSION_1_0;
  }
  app_info.apiVersion =
      detail::select_instance_api_version(vk_api_version, loader_api_version);

  VkInstanceCreateInfo create_info{};
  create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  create_info.pApplicationInfo = &app_info;

  if (params_.enable_validation_layer) {
    if (!check_validation_layer_support()) {
      RHI_LOG_ERROR(
          "Validation layers requested but not available, turning off... "
          "Please make sure Vulkan SDK from https://vulkan.lunarg.com/sdk/home "
          "is installed.");
      params_.enable_validation_layer = false;
    }
  }

  VkDebugUtilsMessengerCreateInfoEXT debug_create_info{};

  if (params_.enable_validation_layer) {
    create_info.enabledLayerCount = (uint32_t)kValidationLayers.size();
    create_info.ppEnabledLayerNames = kValidationLayers.data();

    populate_debug_messenger_create_info(&debug_create_info);
    create_info.pNext = &debug_create_info;
  } else {
    create_info.enabledLayerCount = 0;
    create_info.pNext = nullptr;
  }

  // Response to `DebugPrintf`.
  std::array<VkValidationFeatureEnableEXT, 1> vfes = {
      VK_VALIDATION_FEATURE_ENABLE_DEBUG_PRINTF_EXT};
  VkValidationFeaturesEXT vf = {};
  if (params_.enable_validation_layer) {
    vf.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
    vf.pNext = create_info.pNext;
    vf.enabledValidationFeatureCount = vfes.size();
    vf.pEnabledValidationFeatures = vfes.data();
    create_info.pNext = &vf;
  }

  std::unordered_set<std::string> extensions;
  bool has_physical_device_features2_extension = false;
  for (auto &ext : get_required_extensions(params_.enable_validation_layer)) {
    extensions.insert(std::string(ext));
  }
  for (auto &ext : params_.additional_instance_extensions) {
    extensions.insert(std::string(ext));
  }

  uint32_t num_instance_extensions = 0;
  // FIXME: (penguinliong) This was NOT called when `manual_create` is true.
  vkEnumerateInstanceExtensionProperties(nullptr, &num_instance_extensions,
                                         nullptr);
  std::vector<VkExtensionProperties> supported_extensions(
      num_instance_extensions);
  vkEnumerateInstanceExtensionProperties(nullptr, &num_instance_extensions,
                                         supported_extensions.data());

  for (auto &ext : supported_extensions) {
    std::string name = ext.extensionName;
    if (name == VK_KHR_SURFACE_EXTENSION_NAME) {
      extensions.insert(name);
      ti_device_->vk_caps().surface = true;
    } else if (name == VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME) {
      extensions.insert(name);
      has_physical_device_features2_extension = true;
    } else if (name == VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME) {
      extensions.insert(name);
    } else if (name == VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME) {
      extensions.insert(name);
    } else if (name == VK_EXT_DEBUG_UTILS_EXTENSION_NAME) {
      extensions.insert(name);
    }
  }

  std::vector<const char *> confirmed_extensions;
  confirmed_extensions.reserve(extensions.size());
  for (auto &ext : extensions) {
    confirmed_extensions.push_back(ext.data());
  }

  create_info.enabledExtensionCount = (uint32_t)confirmed_extensions.size();
  create_info.ppEnabledExtensionNames = confirmed_extensions.data();

  VkResult res =
      vkCreateInstance(&create_info, kNoVkAllocCallbacks, &instance_);

  if (res == VK_ERROR_INCOMPATIBLE_DRIVER) {
    // https://www.khronos.org/registry/vulkan/specs/1.2-extensions/man/html/VkApplicationInfo.html
    // Vulkan 1.0 implementation will return this when api version is not 1.0
    // Vulkan 1.1+ implementation will work with maximum version set
    app_info.apiVersion = VK_API_VERSION_1_0;

    res = vkCreateInstance(&create_info, kNoVkAllocCallbacks, &instance_);
  }

  if (res != VK_SUCCESS) {
    instance_ = VK_NULL_HANDLE;
    throw vkapi::result_error(
        res, "vkCreateInstance",
        fmt::format("API {}.{}", VK_VERSION_MAJOR(app_info.apiVersion),
                    VK_VERSION_MINOR(app_info.apiVersion)));
  }

  instance_api_version_ = app_info.apiVersion;
  if (instance_api_version_ < VK_API_VERSION_1_1 &&
      !extensions.count(VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME)) {
    // Vulkan 1.0 exposes VkPhysicalDeviceIDProperties through this extension.
    params_.preferred_device_uuid.reset();
  }
  ti_device_->vk_caps().vk_api_version = instance_api_version_;
  ti_device_->vk_caps().physical_device_features2 =
      detail::supports_physical_device_features2(
          instance_api_version_, has_physical_device_features2_extension);

  VulkanLoader::instance().load_instance(instance_);
}

void VulkanDeviceCreator::query_physical_device_features2(
    VkPhysicalDeviceFeatures2 *features) const {
  RHI_ASSERT(ti_device_->vk_caps().physical_device_features2);
  if (detail::uses_core_physical_device_features2(instance_api_version_)) {
    vkGetPhysicalDeviceFeatures2(physical_device_, features);
  } else {
    vkGetPhysicalDeviceFeatures2KHR(physical_device_, features);
  }
}

void VulkanDeviceCreator::query_physical_device_properties2(
    VkPhysicalDeviceProperties2 *properties,
    VkPhysicalDevice device) const {
  RHI_ASSERT(ti_device_->vk_caps().physical_device_features2);
  if (detail::uses_core_physical_device_features2(instance_api_version_)) {
    vkGetPhysicalDeviceProperties2(device, properties);
  } else {
    vkGetPhysicalDeviceProperties2KHR(device, properties);
  }
}

void VulkanDeviceCreator::setup_debug_messenger() {
  if (!params_.enable_validation_layer) {
    return;
  }
  VkDebugUtilsMessengerCreateInfoEXT create_info{};
  populate_debug_messenger_create_info(&create_info);

  const auto result = create_debug_utils_messenger_ext(
      instance_, &create_info, kNoVkAllocCallbacks, &debug_messenger_);
  if (result != VK_SUCCESS) {
    debug_messenger_ = VK_NULL_HANDLE;
    throw vkapi::result_error(result, "vkCreateDebugUtilsMessengerEXT",
                              "enabling validation messages");
  }
}

void VulkanDeviceCreator::pick_physical_device(
    VkSurfaceKHR test_surface, std::optional<uint32_t> device_index) {
  uint32_t device_count = 0;
  std::vector<VkPhysicalDevice> devices;
  VkResult result;
  do {
    result = vkEnumeratePhysicalDevices(instance_, &device_count, nullptr);
    if (result != VK_SUCCESS)
      throw vkapi::result_error(result, "vkEnumeratePhysicalDevices",
                                "querying device count");
    if (device_count == 0)
      throw std::runtime_error("Vulkan reported no physical devices");
    devices.resize(device_count);
    result =
        vkEnumeratePhysicalDevices(instance_, &device_count, devices.data());
  } while (result == VK_INCOMPLETE);
  if (result != VK_SUCCESS)
    throw vkapi::result_error(result, "vkEnumeratePhysicalDevices",
                              "reading the device list");
  devices.resize(device_count);
  physical_device_ = VK_NULL_HANDLE;

  auto &caps = ti_device_->vk_caps();
  caps.selection_reason = "default_preference";
  const bool query_ids = caps.physical_device_features2 &&
                         (instance_api_version_ >= VK_API_VERSION_1_1 ||
                          params_.preferred_device_uuid);
  std::vector<VkPhysicalDeviceIDProperties> ids(device_count);
  for (uint32_t i = 0; i < device_count; i++) {
    VkPhysicalDeviceProperties2 query{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    auto &properties = query.properties;
    if (query_ids) {
      ids[i].sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
      query.pNext = &ids[i];
      query_physical_device_properties2(&query, devices[i]);
    } else {
      vkGetPhysicalDeviceProperties(devices[i], &properties);
    }

    nvidia_device_count_ += properties.vendorID == kNvidiaVendorId;
    char msg_buf[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128];
    RHI_DEBUG_SNPRINTF(msg_buf, sizeof(msg_buf), "Found Vulkan Device %d (%s)",
                       i, properties.deviceName);
    RHI_LOG_DEBUG(msg_buf);
  }

  const auto &device_id = VulkanLoader::instance().visible_device_id;
  if (device_index) {
    if (*device_index >= devices.size())
      throw std::invalid_argument(
          fmt::format("Requested Vulkan device is unavailable: index {}, "
                      "enumerated {} devices",
                      *device_index, devices.size()));
    if (!supports_required_queues(devices[*device_index], test_surface))
      throw std::invalid_argument(
          fmt::format("Requested Vulkan device is unavailable: device {} lacks "
                      "the required queues",
                      *device_index));
    physical_device_ = devices[*device_index];
    caps.selection_reason = "device_index";
  } else if (!device_id.empty()) {
    int id = std::stoi(device_id);
    if (id < 0 || id >= device_count) {
      char msg_buf[128];
      snprintf(msg_buf, sizeof(msg_buf),
               "TI_VISIBLE_DEVICE=%d is not valid, found %d devices available",
               id, device_count);
      RHI_LOG_ERROR(msg_buf);
      caps.selection_reason = "visible_index_out_of_range_default";
    } else if (supports_required_queues(devices[id], test_surface)) {
      physical_device_ = devices[id];
      caps.selection_reason = "visible_device";
    } else {
      caps.selection_reason = "visible_device_missing_queues_default";
    }
  }

  if (physical_device_ == VK_NULL_HANDLE) {
    std::optional<decltype(device_preference(VK_NULL_HANDLE))> best;
    for (uint32_t i = 0; i < device_count; ++i) {
      const auto device = devices[i];
      if (!supports_required_queues(device, test_surface)) {
        continue;
      }
      if (params_.preferred_device_uuid && query_ids &&
          std::memcmp(ids[i].deviceUUID, params_.preferred_device_uuid->data(),
                      VK_UUID_SIZE) == 0) {
        physical_device_ = device;
        caps.selection_reason = "preferred_device_uuid";
        break;
      }
      const auto score = device_preference(device);
      if (!best || score > *best) {
        physical_device_ = device;
        best = score;
      }
    }
  }
  if (!physical_device_)
    throw std::runtime_error(
        "No Vulkan physical device satisfies the requested queue and "
        "presentation requirements");

  caps.selected_device_index =
      std::find(devices.begin(), devices.end(), physical_device_) -
      devices.begin();
  const auto &selected = ids[caps.selected_device_index];
  caps.ambiguous_device_uuid =
      query_ids && std::count_if(ids.begin(), ids.end(), [&](const auto &id) {
                     return std::memcmp(selected.deviceUUID, id.deviceUUID,
                                        VK_UUID_SIZE) == 0;
                   }) > 1;
  queue_family_indices_ = find_queue_families(physical_device_, test_surface);
}

void VulkanDeviceCreator::create_logical_device(bool manual_create) {
  DeviceCapabilityConfig caps{};

  std::vector<VkDeviceQueueCreateInfo> queue_create_infos;
  std::unordered_set<uint32_t> unique_families;

  if (queue_family_indices_.compute_family.has_value()) {
    unique_families.insert(queue_family_indices_.compute_family.value());
  }
  if (queue_family_indices_.graphics_family.has_value()) {
    unique_families.insert(queue_family_indices_.graphics_family.value());
  }

  // Queues can only be requested at device creation. Keep queue zero for the
  // ordinary runtime and expose the same-family hardware capacity to cold
  // execution-domain preparation, without a fixed software queue limit.
  uint32_t family_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &family_count,
                                          nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &family_count,
                                          families.data());
  const auto compute_family = queue_family_indices_.compute_family.value();
  const auto compute_count = families.at(compute_family).queueCount;
  const auto graphics_family = queue_family_indices_.graphics_family;
  const auto graphics_count = graphics_family &&
      (families.at(*graphics_family).queueFlags & VK_QUEUE_COMPUTE_BIT)
      ? families.at(*graphics_family).queueCount : 1u;
  std::vector<float> queue_priorities(std::max(compute_count, graphics_count), 1.0f);
  for (uint32_t queue_family : unique_families) {
    VkDeviceQueueCreateInfo queueCreateInfo{};
    queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueCreateInfo.queueFamilyIndex = queue_family;
    queueCreateInfo.queueCount = queue_family == compute_family
                                    ? compute_count : graphics_count;
    queueCreateInfo.pQueuePriorities = queue_priorities.data();
    queue_create_infos.push_back(queueCreateInfo);
  }

  VkDeviceCreateInfo create_info{};
  create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  create_info.pQueueCreateInfos = queue_create_infos.data();
  create_info.queueCreateInfoCount = queue_create_infos.size();

  // Get device properties
  VkPhysicalDeviceProperties physical_device_properties{};
  vkGetPhysicalDeviceProperties(physical_device_, &physical_device_properties);

  {
    char msg_buf[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128];
    RHI_DEBUG_SNPRINTF(
        msg_buf, sizeof(msg_buf),
        "Vulkan Device \"%s\" supports Vulkan %d version %d.%d.%d",
        physical_device_properties.deviceName,
        VK_API_VERSION_VARIANT(physical_device_properties.apiVersion),
        VK_API_VERSION_MAJOR(physical_device_properties.apiVersion),
        VK_API_VERSION_MINOR(physical_device_properties.apiVersion),
        VK_API_VERSION_PATCH(physical_device_properties.apiVersion));
    RHI_LOG_DEBUG(msg_buf);
  }

  // (penguinliong) The actual logical device is created with lastest version of
  // Vulkan but we use the device like it has a lower version (if the user
  // wanted a lower version device).
  uint32_t vk_api_version = physical_device_properties.apiVersion;
  ti_device_->vk_caps().vk_api_version = vk_api_version;
  // C-2.4.c: cache descriptor-array hard limit for chunked allocator probe.
  ti_device_->vk_caps().max_per_stage_descriptor_storage_buffers =
      physical_device_properties.limits.maxPerStageDescriptorStorageBuffers;
  ti_device_->vk_caps().max_descriptor_set_storage_buffers =
      physical_device_properties.limits.maxDescriptorSetStorageBuffers;
  ti_device_->vk_caps().max_per_stage_descriptor_sampled_images =
      physical_device_properties.limits.maxPerStageDescriptorSampledImages;
  ti_device_->vk_caps().max_descriptor_set_sampled_images =
      physical_device_properties.limits.maxDescriptorSetSampledImages;
  ti_device_->vk_caps().max_per_stage_descriptor_samplers =
      physical_device_properties.limits.maxPerStageDescriptorSamplers;
  ti_device_->vk_caps().max_descriptor_set_samplers =
      physical_device_properties.limits.maxDescriptorSetSamplers;
  ti_device_->vk_caps().max_per_stage_resources =
      physical_device_properties.limits.maxPerStageResources;
  for (unsigned i = 0; i < 3; ++i) {
    ti_device_->vk_caps().max_ray_dispatch_dimensions[i] =
        std::uint64_t(physical_device_properties.limits.maxComputeWorkGroupCount[i]) *
        physical_device_properties.limits.maxComputeWorkGroupSize[i];
  }
  if (vk_api_version >= VK_API_VERSION_1_3) {
    caps.set(DeviceCapability::spirv_version, 0x10500);
  } else if (vk_api_version >= VK_API_VERSION_1_2) {
    caps.set(DeviceCapability::spirv_version, 0x10500);
  } else if (vk_api_version >= VK_API_VERSION_1_1) {
    caps.set(DeviceCapability::spirv_version, 0x10300);
  } else {
    caps.set(DeviceCapability::spirv_version, 0x10000);
  }

  // Detect extensions
  std::vector<const char *> enabled_extensions;

  uint32_t extension_count = 0;
  // FIXME: (penguinliong) This was NOT called when `manual_create` is true.
  const auto count_result = vkEnumerateDeviceExtensionProperties(
      physical_device_, nullptr, &extension_count, nullptr);
  std::vector<VkExtensionProperties> extension_properties(extension_count);
  const auto enumeration_result = vkEnumerateDeviceExtensionProperties(
      physical_device_, nullptr, &extension_count, extension_properties.data());
  auto &device_evidence = ti_device_->vk_caps();
  if (count_result == VK_SUCCESS && enumeration_result == VK_SUCCESS) {
    device_evidence.atomic_float_enumerated = false;
  }

  const auto has_device_extension = [&](const char *extension_name) {
    return std::any_of(
        extension_properties.begin(), extension_properties.end(),
        [&](const VkExtensionProperties &extension) {
          return std::strcmp(extension.extensionName, extension_name) == 0;
        });
  };
  const auto extension_was_requested = [&](const char *extension_name) {
    return std::find(params_.additional_device_extensions.begin(),
                     params_.additional_device_extensions.end(),
                     extension_name) !=
           params_.additional_device_extensions.end();
  };
  // AS storage is shared by inline queries and ray-tracing pipelines. Keep
  // their optional feature paths independent; Vulkan 1.2 provides the core
  // SPIR-V 1.4 and buffer-device-address dependencies used by this backend.
  // Explicitly configured devices retain their opt-in extension contract.
  const bool explicit_as =
      extension_was_requested(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
  const bool request_as = !manual_create ||
      (explicit_as &&
       extension_was_requested(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME));
  const bool supports_as = vk_api_version >= VK_API_VERSION_1_2 &&
      has_device_extension(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
      has_device_extension(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
  // With CUDA hidden, enabling AS can crash inside vkCreateDevice before it
  // returns a VkResult (Windows 610.88, Linux 595.99.02). Identify the ICD,
  // since translation layers can expose the same vendor ID. Never load CUDA.
  const auto masked_ray_driver = [&] {
    if (!supports_as || (!request_as && !explicit_as) ||
        physical_device_properties.vendorID != kNvidiaVendorId ||
        !ti_device_->vk_caps().physical_device_features2)
      return false;
    const char *mask = std::getenv("CUDA_VISIBLE_DEVICES");
    if (!mask)
      return false;
    VkPhysicalDeviceDriverProperties driver{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties.pNext = &driver;
    query_physical_device_properties2(&properties);
    return detail::masked_nvidia_ray_driver(driver.driverID, mask,
                                            nvidia_device_count_);
  }();
  if (masked_ray_driver && explicit_as) {
    throw std::runtime_error(
        "NVIDIA Vulkan acceleration structures were explicitly requested "
        "but CUDA_VISIBLE_DEVICES hides all CUDA devices");
  }
  const bool acceleration_structure_extensions_available =
      supports_as && request_as && !masked_ray_driver;
  const bool ray_query_extension_available =
      acceleration_structure_extensions_available &&
      has_device_extension(VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
      (!manual_create ||
       extension_was_requested(VK_KHR_RAY_QUERY_EXTENSION_NAME));
  const bool ray_tracing_pipeline_extension_available =
      acceleration_structure_extensions_available &&
      has_device_extension(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) &&
      (!manual_create ||
       extension_was_requested(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME));
  const bool cooperative_matrix_extension_requested =
      !manual_create ||
      extension_was_requested(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  const bool micromap_extension_available =
      acceleration_structure_extensions_available &&
      has_device_extension(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME) &&
      (vk_api_version >= VK_API_VERSION_1_3 ||
       has_device_extension(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME)) &&
      (!manual_create ||
       (extension_was_requested(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME) &&
        (vk_api_version >= VK_API_VERSION_1_3 ||
         extension_was_requested(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME))));
  const bool cooperative_matrix_extension_available =
      vk_api_version >= VK_API_VERSION_1_1 &&
      cooperative_matrix_extension_requested &&
      has_device_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  const bool subgroup_control_available =
      vk_api_version >= VK_API_VERSION_1_3 ||
      (has_device_extension(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) &&
       (!manual_create ||
        extension_was_requested(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)));
  const bool draw_indirect_count_extension_requested =
      !manual_create ||
      extension_was_requested(VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME);
  const bool draw_indirect_count_extension_available =
      vk_api_version < VK_API_VERSION_1_2 &&
      draw_indirect_count_extension_requested &&
      has_device_extension(VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME);
  const bool mesh_shader_extension_requested =
      !manual_create ||
      extension_was_requested(VK_EXT_MESH_SHADER_EXTENSION_NAME);
  const bool mesh_shader_extension_available =
      vk_api_version >= VK_API_VERSION_1_2 &&
      mesh_shader_extension_requested &&
      has_device_extension(VK_EXT_MESH_SHADER_EXTENSION_NAME);

  bool has_swapchain = false;
  // VK_KHR_external_memory became core in Vulkan 1.1.  Exporting the memory
  // object still needs the platform-specific handle extension, so report the
  // capability only when both pieces are available on the device we create.
  bool has_external_memory_base = vk_api_version >= VK_API_VERSION_1_1;
  bool has_external_memory_platform_handle = false;
  bool has_external_semaphore_base = vk_api_version >= VK_API_VERSION_1_1;
  bool has_external_semaphore_platform_handle = false;

  [[maybe_unused]] bool portability_subset_enabled = false;

  for (auto &ext : extension_properties) {
    char msg_buf[256];
    RHI_DEBUG_SNPRINTF(msg_buf, sizeof(msg_buf),
                       "Vulkan device extension {%s} (%x)", ext.extensionName,
                       ext.specVersion);
    RHI_LOG_DEBUG(msg_buf);

    std::string name = std::string(ext.extensionName);

    if (name == "VK_KHR_portability_subset") {
      RHI_LOG_ERROR(
          "Potential non-conformant Vulkan implementation, enabling "
          "VK_KHR_portability_subset");
      portability_subset_enabled = true;
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_SWAPCHAIN_EXTENSION_NAME) {
      has_swapchain = true;
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) {
      device_evidence.atomic_float_enumerated = true;
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_SPIRV_1_4_EXTENSION_NAME) {
      if (caps.get(DeviceCapability::spirv_version) < 0x10400) {
        caps.set(DeviceCapability::spirv_version, 0x10400);
        enabled_extensions.push_back(ext.extensionName);
      }
    } else if (name == VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME) {
      has_external_memory_base = true;
      enabled_extensions.push_back(ext.extensionName);
#if defined(_WIN32) || defined(_WIN64)
    } else if (name == VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME) {
      has_external_memory_platform_handle = true;
      enabled_extensions.push_back(ext.extensionName);
#else
    } else if (name == VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) {
      has_external_memory_platform_handle = true;
      enabled_extensions.push_back(ext.extensionName);
#endif
    } else if (name == VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME) {
      has_external_semaphore_base = true;
      enabled_extensions.push_back(ext.extensionName);
#if defined(_WIN32) || defined(_WIN64)
    } else if (name == VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME) {
      has_external_semaphore_platform_handle = true;
      enabled_extensions.push_back(ext.extensionName);
#else
    } else if (name == VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) {
      has_external_semaphore_platform_handle = true;
      enabled_extensions.push_back(ext.extensionName);
#endif
    } else if (name == VK_KHR_VARIABLE_POINTERS_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_BIND_MEMORY_2_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_PRESENT_MODE_FIFO_LATEST_READY_EXTENSION_NAME ||
               name == VK_EXT_PRESENT_MODE_FIFO_LATEST_READY_EXTENSION_NAME) {
      // Some Windows drivers advertise both the original EXT extension and
      // its KHR alias. The feature structure has the same sType for both, but
      // validation still requires the corresponding advertised parent name.
      // Enable both names when both are present instead of depending on
      // enumeration order.
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME &&
               params_.enable_validation_layer) {
      // VK_KHR_shader_non_semantic_info isn't supported on molten-vk.
      // Tracking issue: https://github.com/KhronosGroup/MoltenVK/issues/1214
      caps.set(DeviceCapability::spirv_has_non_semantic_info, true);
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_8BIT_STORAGE_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (name == VK_KHR_16BIT_STORAGE_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (acceleration_structure_extensions_available &&
               (name == VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME ||
                name == VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
      enabled_extensions.push_back(ext.extensionName);
    } else if ((ray_query_extension_available &&
                name == VK_KHR_RAY_QUERY_EXTENSION_NAME) ||
               (ray_tracing_pipeline_extension_available &&
                name == VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (micromap_extension_available &&
               (name == VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME ||
                name == VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME)) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (cooperative_matrix_extension_available &&
               name == VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (subgroup_control_available &&
               vk_api_version < VK_API_VERSION_1_3 &&
               name == VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (draw_indirect_count_extension_available &&
               name == VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (mesh_shader_extension_available &&
               name == VK_EXT_MESH_SHADER_EXTENSION_NAME) {
      enabled_extensions.push_back(ext.extensionName);
    } else if (std::find(params_.additional_device_extensions.begin(),
                         params_.additional_device_extensions.end(),
                         name) != params_.additional_device_extensions.end()) {
      enabled_extensions.push_back(ext.extensionName);
    }
    // Vulkan doesn't seem to support SPV_KHR_no_integer_wrap_decoration at all.
  }

  ti_device_->vk_caps().external_memory =
      has_external_memory_base && has_external_memory_platform_handle;
  ti_device_->vk_caps().external_semaphore =
      has_external_semaphore_base && has_external_semaphore_platform_handle;

  if (has_swapchain) {
    ti_device_->vk_caps().present = true;
  }

  VkPhysicalDeviceFeatures device_features{};

  VkPhysicalDeviceFeatures device_supported_features;
  vkGetPhysicalDeviceFeatures(physical_device_, &device_supported_features);

  device_features.independentBlend = device_supported_features.independentBlend;
  ti_device_->vk_caps().independent_blend = device_features.independentBlend;
  device_features.vertexPipelineStoresAndAtomics =
      device_supported_features.vertexPipelineStoresAndAtomics;
  device_features.fragmentStoresAndAtomics =
      device_supported_features.fragmentStoresAndAtomics;
  ti_device_->vk_caps().vertex_pipeline_stores_and_atomics =
      device_features.vertexPipelineStoresAndAtomics;
  ti_device_->vk_caps().fragment_stores_and_atomics =
      device_features.fragmentStoresAndAtomics;
  ti_device_->vk_caps().max_color_attachments = physical_device_properties.limits.maxColorAttachments;

  if (device_supported_features.samplerAnisotropy) {
    device_features.samplerAnisotropy = true;
    ti_device_->vk_caps().sampler_anisotropy = true;
  }
  if (device_supported_features.shaderInt16) {
    device_features.shaderInt16 = true;
    caps.set(DeviceCapability::spirv_has_int16, true);
  }
  if (device_supported_features.shaderInt64) {
    device_features.shaderInt64 = true;
    caps.set(DeviceCapability::spirv_has_int64, true);
  }
  if (device_supported_features.shaderFloat64) {
    device_features.shaderFloat64 = true;
    caps.set(DeviceCapability::spirv_has_float64, true);
  }
  if (device_supported_features.shaderStorageImageExtendedFormats) {
    device_features.shaderStorageImageExtendedFormats = true;
    caps.set(DeviceCapability::spirv_has_storage_image_extended_formats, true);
  }
  if (device_supported_features.wideLines) {
    device_features.wideLines = true;
    ti_device_->vk_caps().wide_line = true;
  }
  if (device_supported_features.multiDrawIndirect) {
    device_features.multiDrawIndirect = true;
    ti_device_->vk_caps().multi_draw_indirect = true;
  }
  if (device_supported_features.drawIndirectFirstInstance) {
    device_features.drawIndirectFirstInstance = true;
    ti_device_->vk_caps().draw_indirect_first_instance = true;
  }
  ti_device_->vk_caps().draw_indirect_count =
      draw_indirect_count_extension_available;
  ti_device_->vk_caps().max_draw_indirect_count =
      physical_device_properties.limits.maxDrawIndirectCount;

  if (vk_api_version >= VK_API_VERSION_1_1 &&
      ti_device_->vk_caps().physical_device_features2) {
    VkPhysicalDeviceSubgroupProperties subgroup_properties{};
    subgroup_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    subgroup_properties.pNext = nullptr;

    VkPhysicalDeviceProperties2 physical_device_properties{};
    physical_device_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    physical_device_properties.pNext = &subgroup_properties;

    // Property-only hints: do not enable shader SM/core builtins or require
    // these optional extensions in generated shaders/AOT artifacts.
    VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm_properties{};
    sm_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV;
    VkPhysicalDeviceShaderCoreProperties2AMD core_properties{};
    core_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD;
    if (has_device_extension(VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME))
      subgroup_properties.pNext = &sm_properties;
    else if (has_device_extension(VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME))
      subgroup_properties.pNext = &core_properties;

    query_physical_device_properties2(&physical_device_properties);
    ti_device_->vk_caps().subgroup_size = subgroup_properties.subgroupSize;
    ti_device_->vk_caps().compute_unit_count =
        sm_properties.shaderSMCount ? sm_properties.shaderSMCount
                                    : core_properties.activeComputeUnitCount;

    // Shader intrinsics are emitted in compute stages only.
    const auto compute_operations =
        (subgroup_properties.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
            ? subgroup_properties.supportedOperations
            : 0;
    if (compute_operations &
        VK_SUBGROUP_FEATURE_BASIC_BIT) {
      caps.set(DeviceCapability::spirv_has_subgroup_basic, true);
    }
    if (compute_operations &
        VK_SUBGROUP_FEATURE_VOTE_BIT) {
      caps.set(DeviceCapability::spirv_has_subgroup_vote, true);
    }
    if (compute_operations &
        VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) {
      caps.set(DeviceCapability::spirv_has_subgroup_arithmetic, true);
    }
    if (compute_operations &
        VK_SUBGROUP_FEATURE_BALLOT_BIT) {
      caps.set(DeviceCapability::spirv_has_subgroup_ballot, true);
    }
    if (compute_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) {
      caps.set(DeviceCapability::spirv_has_subgroup_shuffle, true);
    }
    if (compute_operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) {
      caps.set(DeviceCapability::spirv_has_subgroup_shuffle_relative, true);
    }
  }

  create_info.pEnabledFeatures = &device_features;
  create_info.enabledExtensionCount = enabled_extensions.size();
  create_info.ppEnabledExtensionNames = enabled_extensions.data();
  device_evidence.atomic_float_enabled = std::any_of(
      enabled_extensions.begin(), enabled_extensions.end(), [](const char *ext) {
        return std::strcmp(ext, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) == 0;
      });

  void **pNextEnd = (void **)&create_info.pNext;
  VkPhysicalDeviceVulkan12Features core12_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};

  // Use physicalDeviceFeatures2 to features enabled by extensions
  VkPhysicalDeviceVariablePointersFeaturesKHR variable_ptr_feature{};
  variable_ptr_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES_KHR;
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT shader_atomic_float_feature{};
  shader_atomic_float_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
  VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT shader_atomic_float_2_feature{};
  shader_atomic_float_2_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
  VkPhysicalDeviceShaderAtomicInt64Features shader_atomic_int64_feature{};
  shader_atomic_int64_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
  VkPhysicalDeviceFloat16Int8FeaturesKHR shader_f16_i8_feature{};
  shader_f16_i8_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT16_INT8_FEATURES_KHR;

  VkPhysicalDevice8BitStorageFeatures shader_8bit_storage_feature{};
  shader_8bit_storage_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
  VkPhysicalDevice16BitStorageFeatures shader_16bit_storage_feature{};
  shader_16bit_storage_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;

  VkPhysicalDeviceBufferDeviceAddressFeaturesKHR
      buffer_device_address_feature{};
  buffer_device_address_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_KHR;
  VkPhysicalDeviceAccelerationStructureFeaturesKHR
      acceleration_structure_feature{};
  acceleration_structure_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
  VkPhysicalDeviceRayQueryFeaturesKHR ray_query_feature{};
  VkPhysicalDeviceRayTracingPipelineFeaturesKHR ray_tracing_pipeline_feature{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
  VkPhysicalDeviceOpacityMicromapFeaturesEXT micromap_feature{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
  VkPhysicalDeviceSynchronization2Features synchronization2_feature{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
  ray_query_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperative_matrix_feature{};
  cooperative_matrix_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
  VkPhysicalDeviceSubgroupSizeControlFeatures subgroup_control_feature{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
  VkPhysicalDeviceDynamicRenderingFeaturesKHR dynamic_rendering_feature{};
  dynamic_rendering_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
  VkPhysicalDeviceConditionalRenderingFeaturesEXT
      conditional_rendering_feature{};
  conditional_rendering_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
  VkPhysicalDeviceDescriptorIndexingFeatures descriptor_indexing_feature{};
  descriptor_indexing_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
  VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR
      present_mode_fifo_latest_ready_feature{};
  present_mode_fifo_latest_ready_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_MODE_FIFO_LATEST_READY_FEATURES_KHR;
  VkPhysicalDeviceMeshShaderFeaturesEXT mesh_shader_feature{};
  mesh_shader_feature.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;

  if (ti_device_->vk_caps().physical_device_features2) {
    VkPhysicalDeviceFeatures2KHR features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

#define CHECK_EXTENSION(ext)                                          \
  std::find_if(enabled_extensions.begin(), enabled_extensions.end(),  \
               [=](const char *o) { return strcmp(ext, o) == 0; }) != \
      enabled_extensions.end()

    uint32_t vk_api_version = ti_device_->vk_caps().vk_api_version;
#define CHECK_VERSION(major, minor) \
  vk_api_version >= VK_MAKE_API_VERSION(0, major, minor, 0)

    ti_device_->vk_caps().sampler_filter_minmax = CHECK_EXTENSION(VK_EXT_SAMPLER_FILTER_MINMAX_EXTENSION_NAME);
    if (CHECK_VERSION(1, 2)) {
      features2.pNext = &core12_features;
      query_physical_device_features2(&features2);
      const auto supported = core12_features;
      core12_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
      core12_features.drawIndirectCount = supported.drawIndirectCount;
      // Optional cold execution-domain support. Ordinary submissions retain
      // their binary-semaphore path; do not require this feature on old devices.
      core12_features.timelineSemaphore = supported.timelineSemaphore;
      ti_device_->vk_caps().timeline_semaphore = supported.timelineSemaphore;
      ti_device_->vk_caps().draw_indirect_count = supported.drawIndirectCount;
      // These aggregate bits are implied by explicitly enabled extension names.
      // Preserve that intent without copying every supported core feature.
      if (CHECK_EXTENSION(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME))
        core12_features.descriptorIndexing = supported.descriptorIndexing;
      if (CHECK_EXTENSION(VK_KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_EXTENSION_NAME))
        core12_features.samplerMirrorClampToEdge =
            supported.samplerMirrorClampToEdge;
      core12_features.samplerFilterMinmax = supported.samplerFilterMinmax;
      ti_device_->vk_caps().sampler_filter_minmax = core12_features.samplerFilterMinmax;
      if (CHECK_EXTENSION(VK_EXT_SHADER_VIEWPORT_INDEX_LAYER_EXTENSION_NAME)) {
        core12_features.shaderOutputViewportIndex =
            supported.shaderOutputViewportIndex;
        core12_features.shaderOutputLayer = supported.shaderOutputLayer;
      }
    }

    // Variable ptr
    if (CHECK_VERSION(1, 1) ||
        CHECK_EXTENSION(VK_KHR_VARIABLE_POINTERS_EXTENSION_NAME)) {
      features2.pNext = &variable_ptr_feature;
      query_physical_device_features2(&features2);

      if (variable_ptr_feature.variablePointers &&
          variable_ptr_feature.variablePointersStorageBuffer) {
        caps.set(DeviceCapability::spirv_has_variable_ptr, true);
      }
      *pNextEnd = &variable_ptr_feature;
      pNextEnd = &variable_ptr_feature.pNext;
    }

    // Atomic float
    if (*device_evidence.atomic_float_enabled) {
      features2.pNext = &shader_atomic_float_feature;
      query_physical_device_features2(&features2);
      device_evidence.buffer_float32_atomic_add_feature =
          bool(shader_atomic_float_feature.shaderBufferFloat32AtomicAdd);
      device_evidence.shared_float32_atomic_add_feature =
          bool(shader_atomic_float_feature.shaderSharedFloat32AtomicAdd);
      if (shader_atomic_float_feature.shaderBufferFloat32AtomicAdd) {
        caps.set(DeviceCapability::spirv_has_atomic_float_add, true);
      }
      if (shader_atomic_float_feature.shaderBufferFloat64AtomicAdd) {
        caps.set(DeviceCapability::spirv_has_atomic_float64_add, true);
      }
      if (shader_atomic_float_feature.shaderBufferFloat32Atomics) {
        caps.set(DeviceCapability::spirv_has_atomic_float, true);
      }
      if (shader_atomic_float_feature.shaderBufferFloat64Atomics) {
        caps.set(DeviceCapability::spirv_has_atomic_float64, true);
      }
      caps.set(DeviceCapability::spirv_has_shared_atomic_float_add,
               shader_atomic_float_feature.shaderSharedFloat32AtomicAdd);
      caps.set(DeviceCapability::spirv_has_shared_atomic_float64_add,
               shader_atomic_float_feature.shaderSharedFloat64AtomicAdd);
      *pNextEnd = &shader_atomic_float_feature;
      pNextEnd = &shader_atomic_float_feature.pNext;
    }

    // Atomic float 2
    if (CHECK_EXTENSION(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME)) {
      features2.pNext = &shader_atomic_float_2_feature;
      query_physical_device_features2(&features2);
      detail::record_shader_atomic_float2_capabilities(
          caps, shader_atomic_float_2_feature);
      *pNextEnd = &shader_atomic_float_2_feature;
      pNextEnd = &shader_atomic_float_2_feature.pNext;
    }

    // Atomic int64
    if (detail::supports_shader_atomic_int64(
            vk_api_version,
            CHECK_EXTENSION(VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME))) {
      features2.pNext = &shader_atomic_int64_feature;
      query_physical_device_features2(&features2);
      if (device_supported_features.shaderInt64 &&
          (shader_atomic_int64_feature.shaderBufferInt64Atomics ||
           shader_atomic_int64_feature.shaderSharedInt64Atomics)) {
        caps.set(DeviceCapability::spirv_has_atomic_int64,
                 shader_atomic_int64_feature.shaderBufferInt64Atomics);
        caps.set(DeviceCapability::spirv_has_shared_atomic_int64,
                 shader_atomic_int64_feature.shaderSharedInt64Atomics);
        *pNextEnd = &shader_atomic_int64_feature;
        pNextEnd = &shader_atomic_int64_feature.pNext;
      }
    }

    // F16 / I8
    if (CHECK_VERSION(1, 2) ||
        CHECK_EXTENSION(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) {
      features2.pNext = &shader_f16_i8_feature;
      query_physical_device_features2(&features2);

      if (shader_f16_i8_feature.shaderFloat16) {
        caps.set(DeviceCapability::spirv_has_float16, true);
      }
      if (shader_f16_i8_feature.shaderInt8) {
        caps.set(DeviceCapability::spirv_has_int8, true);
      }
      *pNextEnd = &shader_f16_i8_feature;
      pNextEnd = &shader_f16_i8_feature.pNext;
    }

    if (detail::supports_8bit_storage(
            vk_api_version,
            CHECK_EXTENSION(VK_KHR_8BIT_STORAGE_EXTENSION_NAME))) {
      features2.pNext = &shader_8bit_storage_feature;
      query_physical_device_features2(&features2);

      if (shader_8bit_storage_feature.uniformAndStorageBuffer8BitAccess) {
        caps.set(DeviceCapability::spirv_has_int8_storage, true);
      }
      *pNextEnd = &shader_8bit_storage_feature;
      pNextEnd = &shader_8bit_storage_feature.pNext;
    }
    if (CHECK_VERSION(1, 1) ||
        CHECK_EXTENSION(VK_KHR_16BIT_STORAGE_EXTENSION_NAME)) {
      features2.pNext = &shader_16bit_storage_feature;
      query_physical_device_features2(&features2);

      if (shader_16bit_storage_feature.uniformAndStorageBuffer16BitAccess) {
        caps.set(DeviceCapability::spirv_has_int16_storage, true);
      }
      *pNextEnd = &shader_16bit_storage_feature;
      pNextEnd = &shader_16bit_storage_feature.pNext;
    }

    // Buffer Device Address
    if (CHECK_VERSION(1, 2) ||
        CHECK_EXTENSION(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)) {
      features2.pNext = &buffer_device_address_feature;
      query_physical_device_features2(&features2);

      if (buffer_device_address_feature.bufferDeviceAddress) {
        ti_device_->vk_caps().buffer_device_address = true;
        if (device_supported_features.shaderInt64) {
// Temporarily disable it on macOS:
// https://github.com/taichi-dev/taichi/issues/6295
// (penguinliong) Temporarily disabled (until device capability is ready).
#if !defined(__APPLE__) && false
          caps.set(DeviceCapability::spirv_has_physical_storage_buffer, true);
#endif
        }
      }
      *pNextEnd = &buffer_device_address_feature;
      pNextEnd = &buffer_device_address_feature.pNext;
    }

    // AS is the shared resource capability. Query and pipeline support may
    // exist independently; neither consumer is a prerequisite for the other.
    if (acceleration_structure_extensions_available &&
        ti_device_->vk_caps().buffer_device_address) {
      features2.pNext = &acceleration_structure_feature;
      query_physical_device_features2(&features2);

      if (acceleration_structure_feature.accelerationStructure) {
        // This backend uses device AS builds with fixed descriptor bindings.
        acceleration_structure_feature = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        acceleration_structure_feature.accelerationStructure = VK_TRUE;
        *pNextEnd = &acceleration_structure_feature;
        pNextEnd = &acceleration_structure_feature.pNext;
        ti_device_->vk_caps().acceleration_structure = true;
        if (micromap_extension_available) {
          features2.pNext = &micromap_feature;
          query_physical_device_features2(&features2);
          features2.pNext = &synchronization2_feature;
          query_physical_device_features2(&features2);
          if (micromap_feature.micromap &&
              synchronization2_feature.synchronization2) {
            // Only device builds are used. Do not enable capture/replay or
            // host-build features just because the physical device has them.
            micromap_feature.micromapCaptureReplay = VK_FALSE;
            micromap_feature.micromapHostCommands = VK_FALSE;
            *pNextEnd = &micromap_feature;
            pNextEnd = &micromap_feature.pNext;
            *pNextEnd = &synchronization2_feature;
            pNextEnd = &synchronization2_feature.pNext;
            ti_device_->vk_caps().opacity_micromap = true;
            caps.set(DeviceCapability::vulkan_has_opacity_micromap, true);
          }
        }
      }
    }

    if (ti_device_->vk_caps().acceleration_structure &&
        ray_query_extension_available) {
      features2.pNext = &ray_query_feature;
      query_physical_device_features2(&features2);
      if (ray_query_feature.rayQuery) {
        *pNextEnd = &ray_query_feature;
        pNextEnd = &ray_query_feature.pNext;
        ti_device_->vk_caps().ray_query = true;
        caps.set(DeviceCapability::spirv_has_ray_query, true);
      }
    }
    if (ti_device_->vk_caps().acceleration_structure &&
        ray_tracing_pipeline_extension_available) {
      features2.pNext = &ray_tracing_pipeline_feature;
      query_physical_device_features2(&features2);
      if (ray_tracing_pipeline_feature.rayTracingPipeline) {
        // No shader-handle capture/replay, indirect trace or primitive culling
        // is implied by the presence of the basic pipeline feature.
        ray_tracing_pipeline_feature = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        ray_tracing_pipeline_feature.rayTracingPipeline = VK_TRUE;
        *pNextEnd = &ray_tracing_pipeline_feature;
        pNextEnd = &ray_tracing_pipeline_feature.pNext;
        ti_device_->vk_caps().ray_tracing_pipeline = true;
        VkPhysicalDeviceProperties2 properties2{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties2.pNext = &ti_device_->vk_caps().ray_tracing_properties;
        query_physical_device_properties2(&properties2);
      }
    }

    // Native scans and stable radix passes also require full subgroups.
    if (subgroup_control_available) {
      features2.pNext = &subgroup_control_feature;
      query_physical_device_features2(&features2);
      // Current shaders use the device's fixed subgroup width, not an
      // independently requested or varying subgroup size.
      subgroup_control_feature.subgroupSizeControl = VK_FALSE;
      if (subgroup_control_feature.computeFullSubgroups) {
        *pNextEnd = &subgroup_control_feature;
        pNextEnd = &subgroup_control_feature.pNext;
        ti_device_->vk_caps().compute_full_subgroups = true;
      }
    }

    // Cooperative-matrix shapes and component types are device properties,
    // not a CUDA-like fixed tile contract. Enable the feature only when the
    // compute stage is supported and retain the exact admission tuples for
    // later typed lowering.
    if (cooperative_matrix_extension_available) {
      features2.pNext = &cooperative_matrix_feature;
      query_physical_device_features2(&features2);

      VkPhysicalDeviceCooperativeMatrixPropertiesKHR matrix_stage_properties{};
      matrix_stage_properties.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
      VkPhysicalDeviceProperties2 properties2{};
      properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      properties2.pNext = &matrix_stage_properties;
      query_physical_device_properties2(&properties2);

      if (cooperative_matrix_feature.cooperativeMatrix &&
          ti_device_->vk_caps().compute_full_subgroups &&
          (matrix_stage_properties.cooperativeMatrixSupportedStages &
           VK_SHADER_STAGE_COMPUTE_BIT) &&
          vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR != nullptr) {
        std::uint32_t property_count = 0;
        VkResult query_result =
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
                physical_device_, &property_count, nullptr);
        if (query_result == VK_SUCCESS && property_count > 0) {
          std::vector<VkCooperativeMatrixPropertiesKHR> properties(
              property_count);
          for (auto &property : properties) {
            property.sType =
                VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
          }
          query_result = vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
              physical_device_, &property_count, properties.data());
          if (query_result == VK_SUCCESS || query_result == VK_INCOMPLETE) {
            properties.resize(property_count);
            auto &vk_caps = ti_device_->vk_caps();
            vk_caps.cooperative_matrix_supported_stages =
                matrix_stage_properties.cooperativeMatrixSupportedStages;
            vk_caps.cooperative_matrix_properties.reserve(properties.size());
            for (const auto &property : properties) {
              vk_caps.cooperative_matrix_properties.push_back(
                  VulkanCooperativeMatrixProperty{
                      property.MSize,
                      property.NSize,
                      property.KSize,
                      property.AType,
                      property.BType,
                      property.CType,
                      property.ResultType,
                      property.scope,
                      property.saturatingAccumulation == VK_TRUE});
            }
            if (!vk_caps.cooperative_matrix_properties.empty()) {
              cooperative_matrix_feature.cooperativeMatrix = VK_TRUE;
              cooperative_matrix_feature
                  .cooperativeMatrixRobustBufferAccess = VK_FALSE;
              *pNextEnd = &cooperative_matrix_feature;
              pNextEnd = &cooperative_matrix_feature.pNext;
              vk_caps.cooperative_matrix = true;
              caps.set(DeviceCapability::spirv_has_cooperative_matrix, true);
            }
          }
        }
      }
    }

    // Dynamic rendering
    // TODO: Figure out how to integrate this correctly with ImGui,
    //       and then figure out the layout & barrier stuff
    /*
    if (CHECK_EXTENSION(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME)) {
      features2.pNext = &dynamic_rendering_feature;
      query_physical_device_features2(&features2);

      if (dynamic_rendering_feature.dynamicRendering) {
        ti_device_->vk_caps().dynamic_rendering = true;
      }

      *pNextEnd = &dynamic_rendering_feature;
      pNextEnd = &dynamic_rendering_feature.pNext;
    }
    */

    if (CHECK_EXTENSION(VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME)) {
      features2.pNext = &conditional_rendering_feature;
      query_physical_device_features2(&features2);
      const bool supports_conditional_rendering =
          conditional_rendering_feature.conditionalRendering;
      conditional_rendering_feature = {};
      conditional_rendering_feature.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
      if (supports_conditional_rendering) {
        conditional_rendering_feature.conditionalRendering = VK_TRUE;
        ti_device_->vk_caps().conditional_rendering = true;
        *pNextEnd = &conditional_rendering_feature;
        pNextEnd = &conditional_rendering_feature.pNext;
      }
    }

    // Descriptor indexing contains independent admission axes. Graph replay
    // needs both buffer update-after-bind bits, while a fixed-size bindless
    // storage-buffer table needs non-uniform array indexing and may use
    // partially-bound, variable-count, and update-after-bind only when each
    // corresponding bit is supported. Query and retain the complete storage
    // buffer slice instead of collapsing it to one boolean.
    if (CHECK_VERSION(1, 2) ||
        CHECK_EXTENSION(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME)) {
      features2.pNext = &descriptor_indexing_feature;
      query_physical_device_features2(&features2);
      const auto supported_descriptor_indexing = descriptor_indexing_feature;
      auto &descriptor_caps = ti_device_->vk_caps();
      descriptor_caps.descriptor_indexing = true;
      descriptor_caps
          .descriptor_storage_buffer_array_non_uniform_indexing =
          supported_descriptor_indexing
              .shaderStorageBufferArrayNonUniformIndexing;
      descriptor_caps.descriptor_sampled_image_array_non_uniform_indexing =
          supported_descriptor_indexing
              .shaderSampledImageArrayNonUniformIndexing;
      descriptor_caps.descriptor_storage_buffer_update_after_bind =
          supported_descriptor_indexing
              .descriptorBindingStorageBufferUpdateAfterBind;
      descriptor_caps.descriptor_binding_partially_bound =
          supported_descriptor_indexing.descriptorBindingPartiallyBound;
      descriptor_caps.descriptor_binding_variable_count =
          supported_descriptor_indexing.descriptorBindingVariableDescriptorCount;
      descriptor_caps.runtime_descriptor_array =
          supported_descriptor_indexing.runtimeDescriptorArray;
      descriptor_caps.descriptor_update_unused_while_pending =
          supported_descriptor_indexing
              .descriptorBindingUpdateUnusedWhilePending;

      VkPhysicalDeviceDescriptorIndexingProperties descriptor_properties{};
      descriptor_properties.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
      VkPhysicalDeviceProperties2 descriptor_properties2{};
      descriptor_properties2.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      descriptor_properties2.pNext = &descriptor_properties;
      query_physical_device_properties2(&descriptor_properties2);
      descriptor_caps.max_update_after_bind_descriptors_in_all_pools =
          descriptor_properties.maxUpdateAfterBindDescriptorsInAllPools;
      descriptor_caps
          .max_per_stage_descriptor_update_after_bind_storage_buffers =
          descriptor_properties
              .maxPerStageDescriptorUpdateAfterBindStorageBuffers;
      descriptor_caps
          .max_descriptor_set_update_after_bind_storage_buffers =
          descriptor_properties.maxDescriptorSetUpdateAfterBindStorageBuffers;

      const bool supports_graph_descriptor_patch =
          supported_descriptor_indexing
              .descriptorBindingUniformBufferUpdateAfterBind &&
          supported_descriptor_indexing
              .descriptorBindingStorageBufferUpdateAfterBind;
      descriptor_indexing_feature = {};
      descriptor_indexing_feature.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
      descriptor_indexing_feature
          .shaderStorageBufferArrayNonUniformIndexing =
          supported_descriptor_indexing
              .shaderStorageBufferArrayNonUniformIndexing;
      descriptor_indexing_feature.shaderSampledImageArrayNonUniformIndexing =
          supported_descriptor_indexing
              .shaderSampledImageArrayNonUniformIndexing;
      descriptor_indexing_feature
          .descriptorBindingStorageBufferUpdateAfterBind =
          supported_descriptor_indexing
              .descriptorBindingStorageBufferUpdateAfterBind;
      descriptor_indexing_feature.descriptorBindingPartiallyBound =
          supported_descriptor_indexing.descriptorBindingPartiallyBound;
      descriptor_indexing_feature.descriptorBindingVariableDescriptorCount =
          supported_descriptor_indexing
              .descriptorBindingVariableDescriptorCount;
      descriptor_indexing_feature.runtimeDescriptorArray =
          supported_descriptor_indexing.runtimeDescriptorArray;
      descriptor_indexing_feature.descriptorBindingUpdateUnusedWhilePending =
          supported_descriptor_indexing
              .descriptorBindingUpdateUnusedWhilePending;
      if (get_environ_config("TI_VULKAN_GRAPH_STRUCTURAL_PATCH", 1) != 0 &&
          supports_graph_descriptor_patch) {
        descriptor_indexing_feature
            .descriptorBindingUniformBufferUpdateAfterBind = true;
        ti_device_->vk_caps().descriptor_update_after_bind = true;
      }
      *pNextEnd = &descriptor_indexing_feature;
      pNextEnd = &descriptor_indexing_feature.pNext;

      if (descriptor_caps
              .descriptor_sampled_image_array_non_uniform_indexing) {
        const std::uint32_t collection_limit =
            std::min({descriptor_caps.max_per_stage_descriptor_sampled_images,
                      descriptor_caps.max_descriptor_set_sampled_images,
                      descriptor_caps.max_per_stage_descriptor_samplers,
                      descriptor_caps.max_descriptor_set_samplers,
                      descriptor_caps.max_per_stage_resources});
        if (collection_limit > 0) {
          caps.set(DeviceCapability::
                       spirv_has_sampled_image_array_non_uniform_indexing,
                   true);
          caps.set(DeviceCapability::max_sampled_texture_collection_size,
                   collection_limit);
        }
      }
    }

    // Mesh and task shaders are a graphics-provider specialization. Keep the
    // independent task bit and exact dispatch/output limits instead of
    // treating extension presence as executable support.
    if (mesh_shader_extension_available) {
      features2.pNext = &mesh_shader_feature;
      query_physical_device_features2(&features2);
      const bool supported_mesh = mesh_shader_feature.meshShader;
      const bool supported_task = mesh_shader_feature.taskShader;
      if (supported_mesh) {
        VkPhysicalDeviceMeshShaderPropertiesEXT mesh_properties{};
        mesh_properties.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties2.pNext = &mesh_properties;
        query_physical_device_properties2(&properties2);

        mesh_shader_feature = {};
        mesh_shader_feature.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
        mesh_shader_feature.meshShader = VK_TRUE;
        mesh_shader_feature.taskShader = supported_task ? VK_TRUE : VK_FALSE;
        *pNextEnd = &mesh_shader_feature;
        pNextEnd = &mesh_shader_feature.pNext;

        auto &mesh_caps = ti_device_->vk_caps();
        mesh_caps.mesh_shader = true;
        mesh_caps.task_shader = supported_task;
        std::copy_n(mesh_properties.maxTaskWorkGroupCount, 3,
                    mesh_caps.max_task_work_group_count.begin());
        mesh_caps.max_task_work_group_total_count =
            mesh_properties.maxTaskWorkGroupTotalCount;
        mesh_caps.max_task_work_group_invocations =
            mesh_properties.maxTaskWorkGroupInvocations;
        std::copy_n(mesh_properties.maxTaskWorkGroupSize, 3,
                    mesh_caps.max_task_work_group_size.begin());
        std::copy_n(mesh_properties.maxMeshWorkGroupCount, 3,
                    mesh_caps.max_mesh_work_group_count.begin());
        mesh_caps.max_mesh_work_group_total_count =
            mesh_properties.maxMeshWorkGroupTotalCount;
        mesh_caps.max_mesh_work_group_invocations =
            mesh_properties.maxMeshWorkGroupInvocations;
        std::copy_n(mesh_properties.maxMeshWorkGroupSize, 3,
                    mesh_caps.max_mesh_work_group_size.begin());
        mesh_caps.max_mesh_output_vertices =
            mesh_properties.maxMeshOutputVertices;
        mesh_caps.max_mesh_output_primitives =
            mesh_properties.maxMeshOutputPrimitives;
      }
    }

    // FIFO_LATEST_READY present mode
    if (CHECK_EXTENSION(VK_KHR_PRESENT_MODE_FIFO_LATEST_READY_EXTENSION_NAME) ||
        CHECK_EXTENSION(VK_EXT_PRESENT_MODE_FIFO_LATEST_READY_EXTENSION_NAME)) {
      features2.pNext = &present_mode_fifo_latest_ready_feature;
      query_physical_device_features2(&features2);

      if (present_mode_fifo_latest_ready_feature.presentModeFifoLatestReady) {
        ti_device_->vk_caps().present_mode_fifo_latest_ready = true;
        *pNextEnd = &present_mode_fifo_latest_ready_feature;
        pNextEnd = &present_mode_fifo_latest_ready_feature.pNext;
      }
    }
  }

  if (vk_api_version >= VK_API_VERSION_1_2 &&
      ti_device_->vk_caps().physical_device_features2) {
    // VkDeviceCreateInfo-02830 forbids the aggregate alongside its promoted
    // individual structures. Fold only the bits selected by the code above.
    create_info.pNext = detail::fold_vulkan12_feature_chain(
        const_cast<void *>(create_info.pNext), core12_features);
  }

  // Validation is enabled on the instance. Legacy device-layer fields must
  // remain empty, including when the runtime requests validation explicitly.
  create_info.enabledLayerCount = 0;
  create_info.ppEnabledLayerNames = nullptr;
  const auto result = vkCreateDevice(physical_device_, &create_info,
                                     kNoVkAllocCallbacks, &device_);
  if (result != VK_SUCCESS) {
    device_ = VK_NULL_HANDLE;
    throw vkapi::result_error(
        result, "vkCreateDevice",
        fmt::format("device '{}', queue families={}, extensions={}",
                    physical_device_properties.deviceName,
                    create_info.queueCreateInfoCount,
                    create_info.enabledExtensionCount));
  }
  const auto get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(
      vkGetDeviceProcAddr(device_, "vkGetDeviceQueue"));

  // Entry points are optional for ordinary compute/graphics devices. Missing
  // RT symbols disable only this feature, not creation of the Vulkan backend.
  if (ti_device_->vk_caps().ray_tracing_pipeline &&
      (!vkGetDeviceProcAddr(device_, "vkCreateRayTracingPipelinesKHR") ||
       !vkGetDeviceProcAddr(device_, "vkGetRayTracingShaderGroupHandlesKHR") ||
       !vkGetDeviceProcAddr(device_, "vkCmdTraceRaysKHR"))) {
    ti_device_->vk_caps().ray_tracing_pipeline = false;
  }
  if (ti_device_->vk_caps().ray_tracing_pipeline)
    caps.set(DeviceCapability::vulkan_has_ray_tracing_pipeline, true);

  if (queue_family_indices_.compute_family.has_value()) {
    get_device_queue(device_, queue_family_indices_.compute_family.value(), 0,
                     &compute_queue_);
    additional_compute_queues_.resize(compute_count - 1);
    for (uint32_t index = 1; index < compute_count; ++index)
      get_device_queue(device_, compute_family, index,
                       &additional_compute_queues_[index - 1]);
  }
  if (queue_family_indices_.graphics_family.has_value()) {
    get_device_queue(device_, queue_family_indices_.graphics_family.value(), 0,
                     &graphics_queue_);
    if (*graphics_family != compute_family) {
      additional_graphics_queues_.resize(graphics_count - 1);
      for (uint32_t index = 1; index < graphics_count; ++index)
        get_device_queue(device_, *graphics_family, index,
                         &additional_graphics_queues_[index - 1]);
    }
  }

  // Dump capabilities
  caps.dbg_print_all();
  ti_device_->set_caps(std::move(caps));
}

}  // namespace vulkan
}  // namespace taichi::lang
