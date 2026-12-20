

#pragma once

#include <string>
#include <iostream>
#include <stdexcept>
#include <stdio.h>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <array>
#include <optional>
#include <set>
#include <unordered_map>

#ifdef _WIN64
#include <aclapi.h>
#include <dxgi1_2.h>
#include <windows.h>
#include <VersionHelpers.h>
#define _USE_MATH_DEFINES
#endif

#ifdef _WIN64
#define VK_USE_PLATFORM_WIN32_KHR 1
#endif

#include "taichi/rhi/vulkan/vulkan_common.h"
#include "taichi/rhi/common/window_system.h"
#include "taichi/common/filesystem.hpp"

#include <stdarg.h>

#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

namespace taichi::ui {

#define RHI_VERIFY(rhi_call)                                    \
  {                                                             \
    taichi::lang::RhiResult r = rhi_call;                       \
    TI_ASSERT_INFO(r == taichi::lang::RhiResult::success,       \
                   "`{}` failed, error {}", #rhi_call, int(r)); \
  }

#ifdef TI_WITH_GLFW
inline GLFWwindow *create_glfw_window_(const std::string &name,
                                       int screenWidth,
                                       int screenHeight,
                                       int window_pos_x,
                                       int window_pos_y,
                                       bool vsync) {
  if (!taichi::lang::window_system::glfw_context_acquire()) {
    printf("cannot initialize GLFW\n");
    exit(EXIT_FAILURE);
  }
  GLFWwindow *window;

  glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

  window = glfwCreateWindow(screenWidth, screenHeight, name.c_str(), nullptr,
                            nullptr);

  if (!window) {
    taichi::lang::window_system::glfw_context_release();
    exit(EXIT_FAILURE);
  }

  // Reset the window hints to default
  glfwDefaultWindowHints();

  glfwSetWindowPos(window, window_pos_x, window_pos_y);

  glfwShowWindow(window);
  // Invalid for Vulkan
  /*
  if (vsync) {
    glfwSwapInterval(1);
  } else {
    glfwSwapInterval(0);
  }
  */
  return window;
}

#endif

inline std::vector<char> read_file(const std::string &filename) {
  std::ifstream file(std::filesystem::path{filename},
                     std::ios::ate | std::ios::binary);

  if (!file.is_open()) {
    throw std::runtime_error(filename + " failed to open file!");
  }

  size_t fileSize = (size_t)file.tellg();
  std::vector<char> buffer(fileSize);

  file.seekg(0);
  file.read(buffer.data(), fileSize);

  file.close();

  return buffer;
}

}  // namespace taichi::ui
