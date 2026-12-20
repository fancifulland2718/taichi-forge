#include "taichi/ui/common/window_base.h"
#include "taichi/ui/common/glfw_input.h"
#include "taichi/ui/common/input_names.h"
#include "taichi/program/runtime_statistics.h"
#include "taichi/rhi/common/window_system.h"

namespace taichi::ui {

#define CHECK_WINDOW_SHOWING        \
  TI_ERROR_IF(!config_.show_window, \
              "show_window must be True to use this method")

WindowBase::WindowBase(AppConfig config) : config_(config) {
  display_stats_ = {};
  window_layout_.update_dimensions(
      static_cast<float>(std::max(0, config_.width)),
      static_cast<float>(std::max(0, config_.height)),
      std::max(0, config_.width), std::max(0, config_.height));
  if (config_.show_window) {
    glfw_window_ = create_glfw_window_(config_.name, config_.width,
                                       config_.height, config_.window_pos_x,
                                       config_.window_pos_y, config_.vsync);
    glfwSetWindowUserPointer(glfw_window_, this);
    initialize_glfw_input(glfw_window_);
    set_callbacks();
    last_record_time_ = glfwGetTime();
  }
}

void WindowBase::set_callbacks() {
  glfwSetKeyCallback(glfw_window_, key_callback);
  glfwSetCursorPosCallback(glfw_window_, mouse_pos_callback);
  glfwSetMouseButtonCallback(glfw_window_, mouse_button_callback);

  glfwSetCharCallback(glfw_window_, [](GLFWwindow *w, unsigned int codepoint) {
    auto &queue = glfw_input_queue(w);
    if (queue.text) {
      queue.events.push_back({EventType::Text, "", -1, -1, 0, codepoint});
    }
  });
  glfwSetWindowFocusCallback(glfw_window_, [](GLFWwindow *w, int focused) {
    if (!focused) {
      auto *window = static_cast<WindowBase *>(glfwGetWindowUserPointer(w));
      window->input_handler_.clear_pressed();
      glfw_input_queue(w).scancodes.clear();
    }
  });
}

CanvasBase *WindowBase::get_canvas() {
  return nullptr;
}

SceneBase *WindowBase::get_scene() {
  return nullptr;
}

bool WindowBase::show() {
  CHECK_WINDOW_SHOWING;

  double current_time = glfwGetTime();

  if (current_time - last_record_time_ >= 1) {
    double FPS =
        (double)frames_since_last_record_ / (current_time - last_record_time_);
    std::string glfw_window_text =
        config_.name + "  " + std::to_string(FPS) + " FPS";

    glfwSetWindowTitle(glfw_window_, glfw_window_text.c_str());
    last_record_time_ = current_time;
    frames_since_last_record_ = 0;
  }

  poll_events();
  return true;
}

bool WindowBase::can_render_frame() {
  return true;
}

void WindowBase::clear_display_last_flags() {
  display_stats_.last_accepted = false;
  display_stats_.last_submitted = false;
  display_stats_.last_window_submitted = false;
  display_stats_.last_offscreen_submitted = false;
  display_stats_.last_dropped = false;
  display_stats_.last_reused = false;
}

void WindowBase::set_runtime_statistics(
    lang::RuntimeStatistics *runtime_statistics) noexcept {
  runtime_statistics_ = runtime_statistics;
}

void WindowBase::record_display_frame_accepted(
    std::uint64_t accepted_frame_bytes) {
  clear_display_last_flags();
  ++display_stats_.accepted_frames;
  display_stats_.last_accepted = true;
  if (runtime_statistics_) {
    runtime_statistics_->record_display(
        /*accepted=*/true, /*submitted=*/false, /*dropped=*/false,
        accepted_frame_bytes);
  }
}

void WindowBase::record_display_frame_submitted() {
  clear_display_last_flags();
  ++display_stats_.submitted_frames;
  display_stats_.last_submitted = true;
  if (config_.show_window) {
    ++frames_since_last_record_;
    ++display_stats_.window_submitted_frames;
    display_stats_.last_window_submitted = true;
  } else {
    ++display_stats_.offscreen_submitted_frames;
    display_stats_.last_offscreen_submitted = true;
  }
  if (runtime_statistics_) {
    runtime_statistics_->record_display(
        /*accepted=*/false, /*submitted=*/true, /*dropped=*/false, 0);
  }
}

void WindowBase::record_display_render_submission(bool zero_copy) {
  if (zero_copy) {
    ++display_stats_.zero_copy_render_submissions;
  }
  display_stats_.last_render_zero_copy = zero_copy;
}

void WindowBase::record_display_frame_dropped() {
  clear_display_last_flags();
  ++display_stats_.dropped_frames;
  display_stats_.last_dropped = true;
  if (runtime_statistics_) {
    runtime_statistics_->record_display(
        /*accepted=*/false, /*submitted=*/false, /*dropped=*/true, 0);
  }
}

void WindowBase::record_display_frame_reused() {
  clear_display_last_flags();
  ++display_stats_.reused_frames;
  display_stats_.last_reused = true;
}

DisplayStats WindowBase::get_display_stats() const {
  DisplayStats stats = display_stats_;
  if (stats.accepted_frames == 0) {
    stats.last_accepted = false;
  }
  if (stats.submitted_frames == 0) {
    stats.last_submitted = false;
  }
  if (stats.window_submitted_frames == 0) {
    stats.last_window_submitted = false;
  }
  if (stats.offscreen_submitted_frames == 0) {
    stats.last_offscreen_submitted = false;
  }
  if (stats.dropped_frames == 0) {
    stats.last_dropped = false;
  }
  if (stats.reused_frames == 0) {
    stats.last_reused = false;
  }
  if (stats.zero_copy_render_submissions == 0) {
    stats.last_render_zero_copy = false;
  }
  return stats;
}

void WindowBase::reset_display_stats() {
  display_stats_ = {};
}

bool WindowBase::is_pressed(std::string button) {
  if (!glfw_window_) {
    return false;
  }
  int scan = InputNames::number(button, "Scan");
  if (scan >= 0) {
    return glfw_input_queue(glfw_window_).scancodes.count(scan) != 0;
  }
  auto [first, second] = input_names().codes(std::move(button));
  return input_handler_.is_pressed(first) || input_handler_.is_pressed(second);
}

bool WindowBase::is_running() {
  if (config_.show_window) {
    return !glfwWindowShouldClose(glfw_window_);
  }
  return true;
}

void WindowBase::set_is_running(bool value) {
  if (config_.show_window) {
    glfwSetWindowShouldClose(glfw_window_, !value);
  }
}

std::pair<float, float> WindowBase::get_cursor_pos() {
  CHECK_WINDOW_SHOWING;
  float x = input_handler_.last_x();
  float y = 1.0 - input_handler_.last_y();

  return std::make_pair(x, y);
}

std::pair<float, float> WindowBase::get_render_cursor_pos(bool clamp) {
  const auto [x, y] = get_cursor_pos();
  return window_layout_.render_cursor_position(x, y, clamp);
}

std::pair<double, double> WindowBase::get_scroll_delta() {
  return consume_glfw_scroll(glfw_window_);
}

bool WindowBase::is_cursor_in_render_viewport() {
  const auto [x, y] = get_cursor_pos();
  return window_layout_.cursor_in_render_viewport(x, y);
}

bool WindowBase::is_render_input_available() {
  if (!is_cursor_in_render_viewport()) {
    return false;
  }
  auto *window_gui = gui();
  return window_gui == nullptr ||
         (!window_gui->wants_capture_mouse() &&
          !window_gui->wants_capture_keyboard());
}

void WindowBase::configure_edge_region(
    WindowEdge edge,
    const WindowEdgeRegionConfig &config) {
  window_layout_.configure_region(edge, config);
}

void WindowBase::disable_edge_region(WindowEdge edge) {
  window_layout_.disable_region(edge);
}

void WindowBase::set_edge_region_collapsed(WindowEdge edge, bool collapsed) {
  window_layout_.set_region_collapsed(edge, collapsed);
}

void WindowBase::toggle_edge_region(WindowEdge edge) {
  window_layout_.toggle_region(edge);
}

void WindowBase::set_minimum_render_size(float width, float height) {
  window_layout_.set_minimum_render_size(width, height);
}

const WindowLayoutSnapshot &WindowBase::get_window_layout() const noexcept {
  return window_layout_.snapshot();
}

void WindowBase::poll_events() {
  CHECK_WINDOW_SHOWING;
  glfwPollEvents();
}

void WindowBase::set_input_events(bool text, bool repeat) {
  CHECK_WINDOW_SHOWING;
  auto &queue = glfw_input_queue(glfw_window_);
  queue.text = text;
  queue.repeat = repeat;
}

std::vector<InputEvent> WindowBase::get_input_events(EventType tag,
                                                     bool poll,
                                                     bool single) {
  CHECK_WINDOW_SHOWING;
  if (poll) {
    poll_events();
  }
  auto &events = glfw_input_queue(glfw_window_).events;
  std::vector<InputEvent> result;
  for (auto it = events.begin(); it != events.end();) {
    if (tag == EventType::Any || tag == it->tag) {
      result.push_back(std::move(*it));
      it = events.erase(it);
      if (single) {
        break;
      }
    } else {
      ++it;
    }
  }
  return result;
}

// Entry points retained for Python shims using the original Event layout.
std::vector<Event> WindowBase::get_events(EventType tag, bool poll) {
  std::vector<Event> result;
  for (auto &event : get_input_events(tag, poll, false)) {
    result.push_back({event.tag, std::move(event.key)});
  }
  return result;
}

bool WindowBase::get_event(EventType tag, bool poll) {
  auto next = get_input_events(tag, poll, true);
  if (next.empty()) {
    return false;
  }
  current_event_ = {next.front().tag, std::move(next.front().key)};
  return true;
}

// these 2 are used to export the `current_event` field to python
Event WindowBase::get_current_event() {
  CHECK_WINDOW_SHOWING;
  return current_event_;
}
void WindowBase::set_current_event(const Event &event) {
  CHECK_WINDOW_SHOWING;
  current_event_ = event;
}

WindowBase::~WindowBase() {
  if (config_.show_window) {
    destroy_glfw_input(glfw_window_);
    glfwDestroyWindow(glfw_window_);
    taichi::lang::window_system::glfw_context_release();
  }
}

GuiBase *WindowBase::gui() {
  return nullptr;
}

void WindowBase::key_callback(GLFWwindow *glfw_window,
                              int key,
                              int scancode,
                              int action,
                              int mode) {
  auto window =
      reinterpret_cast<WindowBase *>(glfwGetWindowUserPointer(glfw_window));
  window->input_handler_.key_callback(glfw_window, key, scancode, action, mode);
  auto &queue = glfw_input_queue(glfw_window);
  EventType tag;
  if (action == GLFW_PRESS) {
    tag = EventType::Press;
    if (scancode >= 0) {
      queue.scancodes.insert(scancode);
    }
  } else if (action == GLFW_RELEASE) {
    tag = EventType::Release;
    queue.scancodes.erase(scancode);
  } else if (action == GLFW_REPEAT && queue.repeat) {
    tag = EventType::Repeat;
  } else {
    return;
  }
  queue.events.push_back(
      {tag, input_names().label(key, scancode), key, scancode, mode});
}

void WindowBase::mouse_pos_callback(GLFWwindow *glfw_window,
                                    double xpos,
                                    double ypos) {
  auto window =
      reinterpret_cast<WindowBase *>(glfwGetWindowUserPointer(glfw_window));
  window->input_handler_.mouse_pos_callback(glfw_window, xpos, ypos);
}

void WindowBase::mouse_button_callback(GLFWwindow *glfw_window,
                                       int button,
                                       int action,
                                       int modifier) {
  auto window =
      reinterpret_cast<WindowBase *>(glfwGetWindowUserPointer(glfw_window));
  window->input_handler_.mouse_button_callback(glfw_window, button, action,
                                               modifier);
  auto tag = action == GLFW_PRESS ? EventType::Press : EventType::Release;
  glfw_input_queue(glfw_window).events.push_back(
      {tag, input_names().label(button, -1), button, -1, modifier, 0, true});
}

}  // namespace taichi::ui
