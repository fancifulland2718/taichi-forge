#include "taichi/ui/ggui/window.h"
#include "taichi/program/callable.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

#include "taichi/program/program.h"
#include "taichi/ui/utils/utils.h"
#include "taichi/rhi/common/window_system.h"

using taichi::lang::Program;

namespace taichi::ui {

namespace vulkan {

namespace {
using Clock = std::chrono::high_resolution_clock;
constexpr double kUnpacedFpsLimit = 65535.0;

bool should_limit_frame_rate(double fps_limit) {
  return std::isfinite(fps_limit) && fps_limit > 0.0 &&
         fps_limit < kUnpacedFpsLimit;
}

}  // namespace

Window::Window(Program *prog, const AppConfig &config) : WindowBase(config) {
  init(prog, config);
}

void Window::init(Program *prog, const AppConfig &config) {
  set_runtime_statistics(prog ? &prog->runtime_statistics() : nullptr);
  if (config_.show_window) {
    glfwSetFramebufferSizeCallback(glfw_window_, framebuffer_resize_callback);
  }

  renderer_ = std::make_unique<Renderer>();
  renderer_->init(prog, glfw_window_, config, &window_layout_);
  canvas_ = std::make_unique<Canvas>(renderer_.get());
  switch (config.ggui_arch) {
    case Arch::vulkan:
      gui_ = std::make_unique<Gui>(&renderer_->app_context(),
                                   &renderer_->swap_chain(), glfw_window_,
                                   &window_layout_);
      break;
#ifdef TI_WITH_METAL
    case Arch::metal:
      gui_ = std::make_unique<GuiMetal>(
          &renderer_->app_context(), glfw_window_, &window_layout_);
      break;
#endif
    default:
      TI_NOT_IMPLEMENTED;
  }

  fps_limit_ = config.fps_limit;

  if (config_.show_window) {
    resize();
  }
  prepare_for_next_frame();
}

bool Window::show() {
  if (config_.show_window) {
    // Polling can resize the swapchain after the caller populated the GUI.
    const bool pending_widgets = !drawn_frame_ && gui_ && gui_->has_widgets();
    WindowBase::show();
    if (!is_running()) {
      return false;
    }
    if (renderer_->swap_chain().device_lost()) {
      return false;
    }
    if (!framebuffer_available_) {
      // A minimized window must keep pumping events, not wait inside its
      // resize callback. Pending display reads never reached a submission.
      renderer_->discard_pending_frame();
      record_display_frame_dropped();
      prepare_for_next_frame();
      return false;
    }
    if (renderer_->swap_chain().needs_swapchain_recreate()) {
      resize();
    }
    if (pending_widgets && !gui_->has_widgets()) {
      // A format or slot-count change required fresh ImGui resources.
      // Never present just the background of the caller's composed frame.
      renderer_->discard_pending_frame();
      record_display_frame_dropped();
      prepare_for_next_frame();
      return false;
    }
  }
  if (!drawn_frame_) {
    const bool has_gui_work = gui_ && gui_->has_widgets();
    if (config_.show_window && !renderer_->can_accept_frame()) {
      renderer_->discard_pending_frame();
      record_display_frame_dropped();
      prepare_for_next_frame();
      return false;
    }
    if (config_.show_window && !renderer_->has_render_work() &&
        !has_gui_work) {
      prepare_for_next_frame();
      return false;
    }
    if (!draw_frame()) {
      renderer_->discard_pending_frame();
      record_display_frame_dropped();
      prepare_for_next_frame();
      return false;
    }
  }
  if (!config_.show_window) {
    prepare_for_next_frame();
    record_display_frame_submitted();
    return true;
  }
  present_frame();
  prepare_for_next_frame();
  record_display_frame_submitted();
  return true;
}

void Window::prepare_for_next_frame() {
  renderer_->prepare_for_next_frame();
  if (gui_) {
    gui_->prepare_for_next_frame();
  }
  drawn_frame_ = false;
}

bool Window::can_render_frame() {
  if (!config_.show_window) {
    return true;
  }
  return framebuffer_available_ && renderer_ && !drawn_frame_ &&
         !renderer_->has_render_work() &&
         !(gui_ && gui_->has_widgets()) && renderer_->can_accept_frame();
}

void Window::begin_offscreen_frame() {
  TI_ERROR_IF(config_.show_window,
              "Explicit offscreen rendering requires a hidden GGUI window");
  if (drawn_frame_) {
    prepare_for_next_frame();
  }
}

bool Window::render_offscreen_frame() {
  TI_ERROR_IF(config_.show_window,
              "Explicit offscreen rendering requires a hidden GGUI window");
  if (drawn_frame_) {
    return true;
  }
  return draw_frame(/*blocking_acquire=*/true);
}

void Window::set_offscreen_targets(taichi::lang::Texture *color,
                                  taichi::lang::Texture *depth) {
  TI_ERROR_IF(config_.show_window || drawn_frame_,
              "Runtime render targets require a new hidden window");
  renderer_->set_offscreen_targets(color, depth);
  if (config_.ggui_arch == Arch::vulkan) {
    auto *gui = static_cast<Gui *>(gui_.get());
    if (gui->render_pass() != VK_NULL_HANDLE)
      renderer_->prepare_gui(*gui);
  }
}

CanvasBase *Window::get_canvas() {
  return canvas_.get();
}

SceneBase *Window::get_scene() {
  if (!scene_) {
    scene_ = std::make_unique<SceneV2>(renderer_.get());
  }
  return scene_.get();
}

GuiBase *Window::gui() {
  if (config_.ggui_arch == Arch::vulkan)
    renderer_->prepare_gui(*static_cast<Gui *>(gui_.get()));
  return gui_.get();
}

void Window::framebuffer_resize_callback(GLFWwindow *glfw_window_,
                                         int width,
                                         int height) {
  auto window =
      reinterpret_cast<Window *>(glfwGetWindowUserPointer(glfw_window_));
  window->resize();
}

void Window::resize() {
  int width = 0, height = 0;
  glfwGetFramebufferSize(glfw_window_, &width, &height);
  framebuffer_available_ = width > 0 && height > 0;
  if (!framebuffer_available_) {
    // Keep the existing swapchain and its resource owners until restoration
    // or teardown. A later nonzero resize performs the normal retirement.
    return;
  }
  auto *vulkan_gui = config_.ggui_arch == Arch::vulkan
                         ? static_cast<Gui *>(gui_.get()) : nullptr;
  const bool rebuild_gui = vulkan_gui && vulkan_gui->render_pass() != VK_NULL_HANDLE;
  if (vulkan_gui) {
    vulkan_gui->validate_retirement();
    vulkan_gui->retire_draw_readers();
  }
  renderer_->wait_for_in_flight_frames();
  renderer_->app_context().config.width = width;
  renderer_->app_context().config.height = height;

  renderer_->swap_chain().resize(width, height);

  int logical_width = width;
  int logical_height = height;
  glfwGetWindowSize(glfw_window_, &logical_width, &logical_height);
  window_layout_.update_dimensions(
      static_cast<float>(std::max(0, logical_width)),
      static_cast<float>(std::max(0, logical_height)), width, height);

  // config_.width and config_.height are used for computing relative mouse
  // positions, so they need to be updated once the window is resized.
  config_.width = width;
  config_.height = height;
  if (rebuild_gui) {
    // Compatible resources retain an in-progress CPU frame. A cold rebuild
    // ends it and starts an empty one. Refresh empty frames for the new size.
    renderer_->prepare_gui(*vulkan_gui);
    if (drawn_frame_ || !vulkan_gui->has_widgets()) {
      vulkan_gui->prepare_for_next_frame();
    }
  }
}

bool Window::draw_frame(bool blocking_acquire) {
  if (!renderer_->draw_frame(gui_.get(), blocking_acquire)) {
    return false;
  }
  record_display_render_submission(
      renderer_->last_frame_used_shared_cuda_vulkan());
  drawn_frame_ = true;
  return true;
}

void Window::present_frame() {
  if (should_limit_frame_rate(fps_limit_)) {
    const double target = 1000.0 / fps_limit_ - limiter_overshoot_;
    const auto time_now = Clock::now();
    const double time_diff =
        std::chrono::duration<double, std::milli>(time_now - last_frame_time_)
            .count();
    if (target > 0.0 && time_diff <= target) {
      std::this_thread::sleep_until(
          last_frame_time_ + std::chrono::duration<double, std::milli>(target));
      const auto after_sleep = Clock::now();
      const double sleep_diff = std::chrono::duration<double, std::milli>(
                                    after_sleep - last_frame_time_)
                                    .count();
      limiter_overshoot_ = sleep_diff - target;
      last_frame_time_ = after_sleep;
    } else {
      last_frame_time_ = time_now;
      limiter_overshoot_ *= 0.9;
    }
  }
  renderer_->swap_chain().surface().present_surface_image(
      renderer_->get_render_surface_image(),
      {renderer_->get_render_complete_semaphore()});
}

Window::~Window() {
  if (renderer_) {
    auto *vulkan_gui = config_.ggui_arch == Arch::vulkan
                           ? static_cast<Gui *>(gui_.get()) : nullptr;
    try {
      // Unknown font/draw state must fail before owner close or wide fallback.
      if (vulkan_gui)
        vulkan_gui->validate_retirement();
      renderer_->validate_frame_retirement();
      const bool selected_graphics_retired =
          renderer_->retire_selected_vulkan_graphics(vulkan_gui);
      if (!selected_graphics_retired) {
        if (vulkan_gui)
          vulkan_gui->retire_draw_readers();
        renderer_->retire_shared_display_resources();
      }
      renderer_->discard_pending_frame();
      auto &device = renderer_->app_context().device();
      if (!selected_graphics_retired && device.backend_calls_safe()) {
        renderer_->wait_for_in_flight_frames();
        device.wait_idle();
      }
    } catch (...) {
      // Preserve Gui, renderer, attachments and all known/unknown reader
      // owners together. A borrowed allocator cannot be destroyed while
      // these owners still hold allocations, even after device loss.
      if (vulkan_gui) {
        static_cast<taichi::lang::vulkan::VulkanDevice &>(
            renderer_->app_context().device()).quarantine_graphics_resources();
      }
      TI_WARN("GGUI retirement failed; retaining its graphics resources");
      (void)gui_.release();
      (void)renderer_.release();
      return;
    }
  }
  gui_.reset();
  renderer_.reset();
}

std::pair<uint32_t, uint32_t> Window::get_window_shape() {
  return {renderer_->swap_chain().width(), renderer_->swap_chain().height()};
}

void Window::write_image(const std::string &filename) {
  Program::RuntimeResourceSubmissionGuard submission_guard;
  if (auto *program = renderer_->app_context().prog();
      program && program->get_graphics_device() == &renderer_->app_context().device()) {
    submission_guard = program->acquire_runtime_resource_submission_guard();
  }
  if (!drawn_frame_) {
    if (!draw_frame(/*blocking_acquire=*/true)) {
      return;
    }
  }
  renderer_->swap_chain().write_image(filename);
  if (!config_.show_window) {
    prepare_for_next_frame();
  }
}

void Window::copy_depth_buffer_to_ndarray(
    const taichi::lang::Ndarray &depth_arr) {
  if (!drawn_frame_) {
    if (!draw_frame(/*blocking_acquire=*/true)) {
      return;
    }
  }

  if (depth_arr.dtype != taichi::lang::PrimitiveType::f32) {
    TI_ERROR("Data type of depth field must be ti.f32!");
  }
  int w = renderer_->swap_chain().width();
  int h = renderer_->swap_chain().height();

  int size = depth_arr.shape[0];

  if (size != w * h) {
    TI_ERROR("Size of Depth-Ndarray not matched with the window!");
  }

  // We might not have a current program if GGUI is used in external apps to
  // load AOT modules
  Program *prog = renderer_->app_context().prog();

  // Program-owned Ndarrays must remain live until the synchronous graphics
  // copy has completed. AOT DeviceAllocation-backed views have no Program
  // owner and preserve their existing external ownership contract.
  Program::RuntimeResourceSubmissionGuard resource_guard;
  if (Program *owner = depth_arr.owning_program()) {
    TI_ERROR_IF(prog && owner != prog,
                "Depth-Ndarray belongs to a different Program");
    resource_guard = owner->acquire_runtime_resource_submission_guard();
    owner->validate_ndarrays_for_external_submission({&depth_arr});
  }

  if (prog) {
    prog->flush();
  }

  // If there is no current program, VBO information should be provided directly
  // instead of accessing through the current SNode
  if (depth_arr.ndarray_alloc_ == taichi::lang::kDeviceNullAllocation) {
    TI_ERROR("Null Allocation for Depth-Ndarray!");
  }

  auto arr_dev_ptr = depth_arr.ndarray_alloc_.get_ptr();
  renderer_->swap_chain().copy_depth_buffer_to_ndarray(arr_dev_ptr);

  if (!config_.show_window) {
    prepare_for_next_frame();
  }
}

std::vector<uint32_t> &Window::get_image_buffer(uint32_t &w, uint32_t &h) {
  // Synchronous readback cannot join a concurrent runtime Graph batch: its
  // stream wait would precede that batch's submission. Reuse the native gate.
  Program::RuntimeResourceSubmissionGuard submission_guard;
  if (auto *program = renderer_->app_context().prog();
      program && program->get_graphics_device() == &renderer_->app_context().device()) {
    submission_guard = program->acquire_runtime_resource_submission_guard();
  }
  if (!drawn_frame_) {
    TI_ERROR_IF(!draw_frame(/*blocking_acquire=*/true),
                "No current frame is available for readback");
  }
  w = renderer_->swap_chain().width();
  h = renderer_->swap_chain().height();
  auto &img_buffer = renderer_->swap_chain().dump_image_buffer();
  if (!config_.show_window) {
    prepare_for_next_frame();
  }
  return img_buffer;
}

}  // namespace vulkan

}  // namespace taichi::ui
