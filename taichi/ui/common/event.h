#pragma once
#include "taichi/ui/common/input_event.h"
#include "taichi/ui/utils/utils.h"

namespace taichi::ui {

struct Event {
  EventType tag;

  DEFINE_PROPERTY(std::string, key);
};

}  // namespace taichi::ui
