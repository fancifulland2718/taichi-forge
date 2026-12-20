#pragma once

#include <array>
#include <charconv>
#include <initializer_list>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#ifndef GLFW_INCLUDE_NONE
#define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>

namespace taichi::ui {

// GLFW uses disjoint ranges for mouse buttons and physical keyboard tokens.
// Characters produced by a keyboard layout arrive on a separate callback.
class InputNames {
 public:
  InputNames() {
    auto group = [this](int first, std::initializer_list<const char *> names) {
      for (auto name : names) {
        add(first++, name);
      }
    };
    for (int i = GLFW_KEY_A; i <= GLFW_KEY_Z; ++i) {
      add(i, std::string(1, 'a' + i - GLFW_KEY_A));
    }
    for (char c : std::string_view(" ',-./0123456789;=[\\]`")) {
      add(c, std::string(1, c));
    }
    group(GLFW_KEY_WORLD_1, {"World1", "World2"});
    group(GLFW_KEY_ESCAPE, {"Escape", "Return", "Tab", "BackSpace", "Insert",
                            "Delete", "Right", "Left", "Down", "Up", "PageUp",
                            "PageDown", "Home", "End"});
    group(GLFW_KEY_CAPS_LOCK,
          {"CapsLock", "ScrollLock", "NumLock", "PrintScreen", "Pause"});
    for (int i = GLFW_KEY_F1; i <= GLFW_KEY_F25; ++i) {
      add(i, "F" + std::to_string(1 + i - GLFW_KEY_F1));
    }
    for (int i = GLFW_KEY_KP_0; i <= GLFW_KEY_KP_9; ++i) {
      add(i, "KP" + std::to_string(i - GLFW_KEY_KP_0));
    }
    group(GLFW_KEY_KP_DECIMAL, {"KPDecimal", "KPDivide", "KPMultiply",
                                "KPSubtract", "KPAdd", "KPEnter", "KPEqual"});
    add(GLFW_KEY_MENU, "Menu");
    int index = 0;
    for (const std::string name : {"Shift", "Control", "Alt", "Super"}) {
      int left = GLFW_KEY_LEFT_SHIFT + index;
      int right = GLFW_KEY_RIGHT_SHIFT + index;
      ++index;
      labels_[left] = labels_[right] = name;
      codes_[name] = {left, right};
      alias("Left" + name, left);
      alias("Right" + name, right);
    }
    codes_["Ctrl"] = codes_["Control"];
    alias("Enter", GLFW_KEY_ENTER);
    alias("Space", GLFW_KEY_SPACE);
    alias("Backspace", GLFW_KEY_BACKSPACE);
    group(GLFW_MOUSE_BUTTON_1, {"LMB", "RMB", "MMB"});
    for (int i = GLFW_MOUSE_BUTTON_1; i <= GLFW_MOUSE_BUTTON_LAST; ++i) {
      std::string name = "Mouse" + std::to_string(1 + i - GLFW_MOUSE_BUTTON_1);
      if (labels_[i].empty()) {
        add(i, name);
      } else {
        alias(name, i);
      }
    }
  }

  std::string label(int code, int scancode) const {
    if (code == GLFW_KEY_UNKNOWN) {
      return "Scan" + std::to_string(scancode);
    }
    if (code >= 0 && code <= GLFW_KEY_LAST && !labels_[code].empty()) {
      return labels_[code];
    }
    return "Key" + std::to_string(code);
  }

  std::pair<int, int> codes(std::string name) const {
    if (name.size() == 1 && name[0] >= 'A' && name[0] <= 'Z') {
      name[0] += 'a' - 'A';
    }
    auto it = codes_.find(name);
    if (it != codes_.end()) {
      return it->second;
    }
    int code = number(name, "Key");
    return {code >= GLFW_KEY_SPACE ? code : -1, -1};
  }

  static int number(std::string_view name, std::string_view prefix) {
    if (name.size() <= prefix.size() || name.substr(0, prefix.size()) != prefix) {
      return -1;
    }
    int value = -1;
    auto end = name.data() + name.size();
    auto result = std::from_chars(name.data() + prefix.size(), end, value);
    return result.ec == std::errc() && result.ptr == end ? value : -1;
  }

 private:
  std::array<std::string, GLFW_KEY_LAST + 1> labels_;
  std::unordered_map<std::string, std::pair<int, int>> codes_;

  void alias(const std::string &name, int code) {
    codes_[name] = {code, -1};
  }

  void add(int code, const std::string &name) {
    labels_[code] = name;
    alias(name, code);
  }
};

inline const InputNames &input_names() {
  static const InputNames names;
  return names;
}

}  // namespace taichi::ui
