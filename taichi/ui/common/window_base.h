#pragma once

#include <string>
#include "taichi/ui/utils/utils.h"
#include "input_handler.h"

#include <vector>
#include <unordered_map>
#include <queue>
#include <list>
#include <tuple>
#include <cstdint>

#include "taichi/ui/common/canvas_base.h"
#include "taichi/ui/common/event.h"
#include "taichi/ui/common/gui_base.h"
#include "taichi/ui/common/window_layout.h"
#include "taichi/ui/common/app_config.h"
#include "taichi/program/ndarray.h"

struct GLFWwindow;

namespace taichi::lang {
class RuntimeStatistics;
}  // namespace taichi::lang

namespace taichi::ui {

struct DisplayStats {
  uint64_t accepted_frames{0};
  uint64_t submitted_frames{0};
  uint64_t window_submitted_frames{0};
  uint64_t offscreen_submitted_frames{0};
  uint64_t dropped_frames{0};
  uint64_t reused_frames{0};
  uint64_t zero_copy_render_submissions{0};
  bool last_accepted{false};
  bool last_submitted{false};
  bool last_window_submitted{false};
  bool last_offscreen_submitted{false};
  bool last_dropped{false};
  bool last_reused{false};
  bool last_render_zero_copy{false};
};

class WindowBase {
 public:
  bool is_pressed(std::string button);

  bool is_running();

  void set_is_running(bool value);

  std::pair<float, float> get_cursor_pos();

  std::pair<double, double> get_scroll_delta();

  std::pair<float, float> get_render_cursor_pos(bool clamp = false);

  bool is_cursor_in_render_viewport();

  bool is_render_input_available();

  void configure_edge_region(WindowEdge edge,
                             const WindowEdgeRegionConfig &config);

  void disable_edge_region(WindowEdge edge);

  void set_edge_region_collapsed(WindowEdge edge, bool collapsed);

  void toggle_edge_region(WindowEdge edge);

  void set_minimum_render_size(float width, float height);

  const WindowLayoutSnapshot &get_window_layout() const noexcept;

  void poll_events();

  void set_input_events(bool text, bool repeat);

  std::vector<InputEvent> get_input_events(EventType tag, bool poll, bool single);

  std::vector<Event> get_events(EventType tag, bool poll = true);

  bool get_event(EventType tag, bool poll = true);

  Event get_current_event();

  void set_current_event(const Event &event);

  virtual CanvasBase *get_canvas();

  virtual SceneBase *get_scene();

  virtual bool show();

  virtual bool can_render_frame();

  virtual void record_display_frame_accepted(
      std::uint64_t accepted_frame_bytes = 0);

  virtual void record_display_frame_dropped();

  virtual DisplayStats get_display_stats() const;

  virtual void reset_display_stats();

  virtual std::pair<uint32_t, uint32_t> get_window_shape() = 0;

  virtual void write_image(const std::string &filename) = 0;

  virtual void copy_depth_buffer_to_ndarray(const taichi::lang::Ndarray &) = 0;

  virtual std::vector<uint32_t> &get_image_buffer(uint32_t &w, uint32_t &h) = 0;

  virtual GuiBase *gui();

  virtual ~WindowBase();

 protected:
  AppConfig config_;
  GLFWwindow *glfw_window_{nullptr};
  InputHandler input_handler_;
  WindowLayoutState window_layout_;

  // Window submission rate, excluding event-only/dropped show() calls.
  // This is not a count of images scanned out by the display.
  double last_record_time_{0.0};
  int frames_since_last_record_{0};

  // Keep the split runtime layout. The live queue belongs to WindowInput.
  std::list<Event> events_;
  Event current_event_{EventType::Any, ""};
  DisplayStats display_stats_;
  lang::RuntimeStatistics *runtime_statistics_{nullptr};

 protected:
  explicit WindowBase(AppConfig config);

  void set_runtime_statistics(
      lang::RuntimeStatistics *runtime_statistics) noexcept;

  void set_callbacks();

  void record_display_frame_submitted();

  void record_display_render_submission(bool zero_copy);

  void record_display_frame_reused();

  void clear_display_last_flags();

  static void key_callback(GLFWwindow *glfw_window,
                           int key,
                           int scancode,
                           int action,
                           int mode);

  static void mouse_pos_callback(GLFWwindow *glfw_window,
                                 double xpos,
                                 double ypos);

  static void mouse_button_callback(GLFWwindow *glfw_window,
                                    int button,
                                    int action,
                                    int modifier);
};

}  // namespace taichi::ui
