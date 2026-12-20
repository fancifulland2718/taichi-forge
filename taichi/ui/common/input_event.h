#pragma once

#include <string>

namespace taichi::ui {

enum class EventType : int { Any = 0, Press, Release, Repeat, Text };

// Keep the legacy Event returned by the split runtime ABI unchanged.
struct InputEvent {
  EventType tag{EventType::Any};
  std::string key;
  int code{-1};
  int scancode{-1};
  int modifiers{0};
  unsigned int codepoint{0};
  bool mouse{false};
};

}  // namespace taichi::ui
