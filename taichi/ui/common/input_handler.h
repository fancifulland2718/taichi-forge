#pragma once
#include <memory>
#include <functional>
#include <vector>
#include "taichi/ui/utils/utils.h"

#ifndef GLFW_INCLUDE_NONE
#define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>

namespace taichi::ui {

class InputHandler {
 public:
  void key_callback(GLFWwindow *window,
                    int key,
                    int scancode,
                    int action,
                    int mode) {
    update(key, action);
    for (auto f : user_key_callbacks_) {
      f(key, action);
    }
  }

  void mouse_pos_callback(GLFWwindow *window, double xpos, double ypos) {
    if (first_mouse_) {
      last_x_ = xpos;
      last_y_ = ypos;
      first_mouse_ = false;
    }

    int w, h;
    glfwGetWindowSize(window, &w, &h);

    if (w <= 0 || h <= 0) {
      return;
    }
    last_x_ = xpos / double(w);
    last_y_ = ypos / double(h);

    for (auto f : user_mouse_pos_callbacks_) {
      f(xpos, ypos);
    }
  }

  void mouse_button_callback(GLFWwindow *window,
                             int button,
                             int action,
                             int modifier) {
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
      if (action == GLFW_PRESS) {
        left_mouse_down_ = true;
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_HIDDEN);
      }
      if (action == GLFW_RELEASE) {
        left_mouse_down_ = false;
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
      }
    }
    update(button, action);
    for (auto f : user_mouse_button_callbacks_) {
      f(button, action);
    }
  }

  bool is_pressed(int key) const {
    return key >= 0 && key < keys_.size() && keys_[key];
  }

  void clear_pressed() {
    std::fill(keys_.begin(), keys_.end(), false);
  }

  float last_x() {
    return last_x_;
  }

  float last_y() {
    return last_y_;
  }

  void add_key_callback(std::function<void(int, int)> f) {
    user_key_callbacks_.push_back(f);
  }
  void add_mouse_pos_callback(std::function<void(double, double)> f) {
    user_mouse_pos_callbacks_.push_back(f);
  }
  void add_mouse_button_callback(std::function<void(int, int)> f) {
    user_mouse_button_callbacks_.push_back(f);
  }

  InputHandler() : keys_(1024, false) {
  }

 private:
  void update(int code, int action) {
    // GLFW_KEY_UNKNOWN is -1. Its physical state is tracked by scancode.
    if (code >= 0 && code < keys_.size() && action != GLFW_REPEAT) {
      keys_[code] = action == GLFW_PRESS;
    }
  }

  bool first_mouse_ = true;

  bool left_mouse_down_ = false;

  std::vector<bool> keys_;
  float last_x_ = 0;
  float last_y_ = 0;

  std::vector<std::function<void(int, int)>> user_key_callbacks_;
  std::vector<std::function<void(double, double)>> user_mouse_pos_callbacks_;
  std::vector<std::function<void(int, int)>> user_mouse_button_callbacks_;
};

}  // namespace taichi::ui
