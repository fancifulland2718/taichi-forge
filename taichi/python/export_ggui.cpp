
#include <algorithm>
#include <cstdint>
#include <vector>
#include "pybind11/pybind11.h"
#include <pybind11/numpy.h>
#include "pybind11/stl.h"

#include "taichi/common/interface.h"
#include "taichi/common/core.h"

namespace py = pybind11;

namespace {
uint32_t display_channel(uint8_t value) {
  return value;
}

uint32_t display_channel(float value) {
  return static_cast<int>(std::max(0.0f, std::min(1.0f, value)) * 255.0f);
}

// A mapped borrowed Runtime holds the Program submission guard. This CPU
// converter must not launch a frontend kernel or acquire a tree lifecycle lock.
template <int Channels, typename T>
void pack_display_pixels(const T *src, uint32_t *dst, py::ssize_t pixels) {
  for (py::ssize_t i = 0; i < pixels; ++i) {
    if constexpr (Channels == 0) {  // Scalar grayscale, as distinct from vec1.
      dst[i] = 0xff000000u | (display_channel(src[i]) * 0x010101u);
    } else {
      uint32_t pixel = Channels == 4 ? 0u : 0xff000000u;
      for (int k = 0; k < Channels; ++k) {
        pixel |= display_channel(src[i * Channels + k]) << (8 * k);
      }
      dst[i] = pixel;
    }
  }
}

template <typename T>
void pack_cpu_display(const py::array_t<T, py::array::c_style> &src,
                      py::array_t<uint32_t, py::array::c_style> dst) {
  if ((src.ndim() != 2 && src.ndim() != 3) || dst.ndim() != 2 ||
      src.shape(0) != dst.shape(0) || src.shape(1) != dst.shape(1) ||
      (src.ndim() == 3 && (src.shape(2) < 1 || src.shape(2) > 4))) {
    throw py::value_error("Expected matching 2D images with one to four channels");
  }
  const auto *input = src.data();
  auto *output = dst.mutable_data();
  const auto pixels = dst.size();
  const auto channels = src.ndim() == 2 ? 0 : src.shape(2);
  py::gil_scoped_release release;
  switch (channels) {
    case 0: return pack_display_pixels<0>(input, output, pixels);
    case 1: return pack_display_pixels<1>(input, output, pixels);
    case 2: return pack_display_pixels<2>(input, output, pixels);
    case 3: return pack_display_pixels<3>(input, output, pixels);
    case 4: return pack_display_pixels<4>(input, output, pixels);
  }
}

void export_cpu_display_packing(py::module &m) {
  m.def("_pack_cpu_display_rgba8", &pack_cpu_display<float>,
        py::arg("src").noconvert(), py::arg("dst").noconvert());
  m.def("_pack_cpu_display_rgba8", &pack_cpu_display<uint8_t>,
        py::arg("src").noconvert(), py::arg("dst").noconvert());
}
}  // namespace

#ifdef TI_WITH_GGUI

#include "taichi/ui/utils/utils.h"
#include "taichi/ui/common/window_base.h"
#include "taichi/ui/ggui/window.h"
#include "taichi/ui/common/canvas_base.h"
#include "taichi/ui/common/camera.h"
#include "taichi/ui/ggui/canvas.h"
#include "taichi/ui/ggui/scene.h"
#include "taichi/rhi/vulkan/vulkan_loader.h"
#include "taichi/rhi/arch.h"
#include "taichi/program/field_info.h"
#include "taichi/program/storage_view.h"
#include "taichi/ui/common/gui_base.h"
#include "taichi/program/ndarray.h"
#ifdef TI_WITH_VULKAN
#include "taichi/runtime/vulkan_execution_domain.h"
#endif
#ifdef TI_WITH_CUDA
#include "taichi/runtime/cuda/execution_domain.h"
#endif
#include <memory>

#ifndef TI_WITH_LLVM
#if defined(_WIN64)
typedef signed __int64 ssize_t;
#endif /* _WIN64 */
#endif /* TI_WITH_LLVM */

namespace taichi::ui {

using namespace taichi::lang;

glm::vec3 tuple_to_vec3(pybind11::tuple t) {
  return glm::vec3(t[0].cast<float>(), t[1].cast<float>(), t[2].cast<float>());
}

pybind11::tuple vec3_to_tuple(glm::vec3 v) {
  return pybind11::make_tuple(v.x, v.y, v.z);
}

template <typename T>
py::bytes raster_uniform_bytes(const T &value) {
  static_assert(std::is_trivially_copyable_v<T>);
  return py::bytes(reinterpret_cast<const char *>(&value), sizeof(T));
}

// Here we convert the 2d-array to numpy array using pybind. Refs:
// https://pybind11.readthedocs.io/en/stable/advanced/pycpp/numpy.html?highlight=array_t#vectorizing-functions
// https://stackoverflow.com/questions/44659924/returning-numpy-arrays-via-pybind11
py::array_t<float> mat4_to_nparray(glm::mat4 mat) {
  // Here we must explicitly pass args using py::detail::any_container<ssize_t>.
  // Refs:
  // https://stackoverflow.com/questions/54055530/error-no-matching-function-for-call-to-pybind11buffer-infobuffer-info
  return py::array_t<float>(
      py::detail::any_container<ssize_t>({4, 4}),  // shape (rows, cols)
      py::detail::any_container<ssize_t>(
          {sizeof(float) * 4, sizeof(float)}),  // strides in bytes
      glm::value_ptr(mat),                      // buffer pointer
      nullptr);
}

struct PyGui {
  GuiBase *gui;  // not owned
  void set_font_scale(float scale) {
    gui->set_font_scale(scale);
  }
  void set_font_scale_from_window_height(float reference_height,
                                         float reference_scale) {
    gui->set_font_scale_from_window_height(reference_height, reference_scale);
  }
  float get_font_scale() const {
    return gui->get_font_scale();
  }
  void set_font_size(float size) {
    gui->set_font_size(size);
  }
  void set_font_size_from_window_height(float reference_height,
                                        float reference_size,
                                        float minimum_size,
                                        float maximum_size) {
    gui->set_font_size_from_window_height(reference_height, reference_size,
                                          minimum_size, maximum_size);
  }
  float get_font_size() const {
    return gui->get_font_size();
  }
  void set_font_zoom(float zoom) {
    gui->set_font_zoom(zoom);
  }
  void adjust_font_zoom(float delta) {
    gui->adjust_font_zoom(delta);
  }
  void reset_font_zoom() {
    gui->reset_font_zoom();
  }
  float get_font_zoom() const {
    return gui->get_font_zoom();
  }
  void set_font_shortcuts_enabled(bool enabled) {
    gui->set_font_shortcuts_enabled(enabled);
  }
  void begin(std::string name, float x, float y, float width, float height) {
    gui->begin(name, x, y, width, height);
  }
  void begin_auto(std::string name, float x, float y, float width) {
    gui->begin_auto(name, x, y, width);
  }
  bool begin_collapsible_section(std::string name, bool default_open) {
    return gui->begin_collapsible_section(name, default_open);
  }
  void end_collapsible_section() {
    gui->end_collapsible_section();
  }
  bool begin_edge_region(std::string name, std::string edge) {
    return gui->begin_edge_region(name, parse_window_edge(edge));
  }
  void end_edge_region(std::string edge) {
    gui->end_edge_region(parse_window_edge(edge));
  }
  void end() {
    gui->end();
  }
  void text(std::string text) {
    gui->text(text);
  }
  void text_colored(std::string text, py::tuple color) {
    gui->text(text, tuple_to_vec3(color));
  }
  bool checkbox(std::string name, bool old_value) {
    return gui->checkbox(name, old_value);
  }
  int slider_int(std::string name, int old_value, int minimum, int maximum) {
    return gui->slider_int(name, old_value, minimum, maximum);
  }
  float slider_float(std::string name,
                     float old_value,
                     float minimum,
                     float maximum) {
    return gui->slider_float(name, old_value, minimum, maximum);
  }
  py::tuple color_edit_3(std::string name, py::tuple old_value) {
    glm::vec3 old_color = tuple_to_vec3(old_value);
    glm::vec3 new_color = gui->color_edit_3(name, old_color);
    return vec3_to_tuple(new_color);
  }
  bool button(std::string name) {
    return gui->button(name);
  }
};

struct PyCamera {
  Camera camera;
  void position(float x, float y, float z) {
    camera.position = glm::vec3(x, y, z);
  }
  void lookat(float x, float y, float z) {
    camera.lookat = glm::vec3(x, y, z);
  }
  void up(float x, float y, float z) {
    camera.up = glm::vec3(x, y, z);
  }
  void projection_mode(ProjectionMode mode) {
    camera.projection_mode = mode;
  }
  void fov(float fov_) {
    camera.fov = fov_;
  }
  void left(float left_) {
    camera.left = left_;
  }
  void right(float right_) {
    camera.right = right_;
  }
  void top(float top_) {
    camera.top = top_;
  }
  void bottom(float bottom_) {
    camera.bottom = bottom_;
  }
  void z_near(float z_near_) {
    camera.z_near = z_near_;
  }
  void z_far(float z_far_) {
    camera.z_far = z_far_;
  }
  py::array_t<float> get_view_matrix() {
    return mat4_to_nparray(camera.get_view_matrix());
  }
  py::array_t<float> get_projection_matrix(float aspect_ratio) {
    return mat4_to_nparray(camera.get_projection_matrix(aspect_ratio));
  }
  py::bytes raster_scene_uniforms(uint32_t width,
                                 uint32_t height,
                                 py::tuple ambient,
                                 int32_t point_light_count) {
    if (!width || !height || point_light_count < 0) {
      throw py::value_error(
          "Raster uniforms require positive dimensions and nonnegative light count");
    }
    const auto scene = camera.raster_scene_data(
        float(width) / float(height), tuple_to_vec3(ambient), point_light_count);
    return raster_uniform_bytes(
        make_raster_scene_uniforms(scene, width, height, camera.fov));
  }
};

struct PyScene {
  SceneBase *scene;  // owned

  PyScene() {
    // todo: support other ggui backends
    scene = new vulkan::Scene();
  }

  void set_camera(PyCamera camera) {
    scene->set_camera(camera.camera);
  }

  void lines(FieldInfo vbo,
             FieldInfo indices,
             bool has_per_vertex_color,
             py::tuple color_,
             float width,
             float draw_index_count,
             float draw_first_index,
             float draw_vertex_count,
             float draw_first_vertex) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.indices = indices;
    renderable_info.has_per_vertex_color = has_per_vertex_color;
    renderable_info.has_user_customized_draw = true;
    renderable_info.draw_index_count = (int)draw_index_count;
    renderable_info.draw_first_index = (int)draw_first_index;
    renderable_info.draw_vertex_count = (int)draw_vertex_count;
    renderable_info.draw_first_vertex = (int)draw_first_vertex;

    SceneLinesInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color_);
    info.width = width;

    return scene->lines(info);
  }

  void mesh(FieldInfo vbo,
            bool has_per_vertex_color,
            FieldInfo indices,
            py::tuple color,
            bool two_sided,
            float draw_index_count,
            float draw_first_index,
            float draw_vertex_count,
            float draw_first_vertex,
            bool show_wireframe) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.has_per_vertex_color = has_per_vertex_color;
    renderable_info.indices = indices;
    renderable_info.has_user_customized_draw = true;
    renderable_info.draw_index_count = (int)draw_index_count;
    renderable_info.draw_first_index = (int)draw_first_index;
    renderable_info.draw_vertex_count = (int)draw_vertex_count;
    renderable_info.draw_first_vertex = (int)draw_first_vertex;
    renderable_info.display_mode = show_wireframe
                                       ? taichi::lang::PolygonMode::Line
                                       : taichi::lang::PolygonMode::Fill;

    MeshInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color);
    info.two_sided = two_sided;

    scene->mesh(info);
  }

  void particles(FieldInfo vbo,
                 bool has_per_vertex_color,
                 bool has_per_vertex_radius,
                 py::tuple color_,
                 float radius,
                 float draw_vertex_count,
                 float draw_first_vertex) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.has_user_customized_draw = true;
    renderable_info.has_per_vertex_color = has_per_vertex_color;
    renderable_info.has_per_vertex_radius = has_per_vertex_radius;
    renderable_info.draw_vertex_count = (int)draw_vertex_count;
    renderable_info.draw_first_vertex = (int)draw_first_vertex;

    ParticlesInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color_);
    info.radius = radius;

    scene->particles(info);
  }

  void mesh_instance(FieldInfo vbo,
                     bool has_per_vertex_color,
                     FieldInfo indices,
                     py::tuple color,
                     bool two_sided,
                     FieldInfo transforms,
                     float draw_instance_count,
                     float draw_first_instance,
                     float draw_index_count,
                     float draw_first_index,
                     float draw_vertex_count,
                     float draw_first_vertex,
                     bool show_wireframe) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.has_per_vertex_color = has_per_vertex_color;
    renderable_info.indices = indices;
    renderable_info.has_user_customized_draw = true;
    renderable_info.draw_index_count = (int)draw_index_count;
    renderable_info.draw_first_index = (int)draw_first_index;
    renderable_info.draw_vertex_count = (int)draw_vertex_count;
    renderable_info.draw_first_vertex = (int)draw_first_vertex;
    renderable_info.display_mode = show_wireframe
                                       ? taichi::lang::PolygonMode::Line
                                       : taichi::lang::PolygonMode::Fill;

    MeshInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color);
    info.two_sided = two_sided;
    if (transforms.valid) {
      info.start_instance = (int)draw_first_instance;
      info.num_instances =
          (draw_instance_count + info.start_instance) > transforms.shape[0]
              ? (transforms.shape[0] - info.start_instance)
              : (int)draw_instance_count;
    }
    info.mesh_attribute_info.mesh_attribute = transforms;
    info.mesh_attribute_info.has_attribute = transforms.valid;

    scene->mesh(info);
  }

  void point_light(py::tuple pos_, py::tuple color_) {
    glm::vec3 pos = tuple_to_vec3(pos_);
    glm::vec3 color = tuple_to_vec3(color_);
    scene->point_light(pos, color);
  }

  void ambient_light(py::tuple color_) {
    glm::vec3 color = tuple_to_vec3(color_);
    scene->ambient_light(color);
  }

  ~PyScene() {
    delete scene;
  }
};

struct PySceneV2 {
  SceneBase *scene;  // not owned

  py::tuple raster_ambient_light() const {
    return vec3_to_tuple(scene->ambient_light_color_);
  }

  void set_camera(PyCamera camera) {
    scene->set_camera(camera.camera);
  }

  void lines(FieldInfo vbo,
             FieldInfo indices,
             bool has_per_vertex_color,
             py::tuple color_,
             float width,
             float draw_index_count,
             float draw_first_index,
             float draw_vertex_count,
             float draw_first_vertex) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.indices = indices;
    renderable_info.has_per_vertex_color = has_per_vertex_color;
    renderable_info.has_user_customized_draw = true;
    renderable_info.draw_index_count = (int)draw_index_count;
    renderable_info.draw_first_index = (int)draw_first_index;
    renderable_info.draw_vertex_count = (int)draw_vertex_count;
    renderable_info.draw_first_vertex = (int)draw_first_vertex;

    SceneLinesInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color_);
    info.width = width;

    return scene->lines(info);
  }

  void mesh(FieldInfo vbo,
            bool has_per_vertex_color,
            FieldInfo indices,
            py::tuple color,
            bool two_sided,
            float draw_index_count,
            float draw_first_index,
            float draw_vertex_count,
            float draw_first_vertex,
            bool show_wireframe) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.has_per_vertex_color = has_per_vertex_color;
    renderable_info.indices = indices;
    renderable_info.has_user_customized_draw = true;
    renderable_info.draw_index_count = (int)draw_index_count;
    renderable_info.draw_first_index = (int)draw_first_index;
    renderable_info.draw_vertex_count = (int)draw_vertex_count;
    renderable_info.draw_first_vertex = (int)draw_first_vertex;
    renderable_info.display_mode = show_wireframe
                                       ? taichi::lang::PolygonMode::Line
                                       : taichi::lang::PolygonMode::Fill;

    MeshInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color);
    info.two_sided = two_sided;

    scene->mesh(info);
  }

  void particles(FieldInfo vbo,
                 bool has_per_vertex_color,
                 bool has_per_vertex_radius,
                 py::tuple color_,
                 float radius,
                 float draw_vertex_count,
                 float draw_first_vertex) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.has_user_customized_draw = true;
    renderable_info.has_per_vertex_color = has_per_vertex_color;
    renderable_info.has_per_vertex_radius = has_per_vertex_radius;
    renderable_info.draw_vertex_count = (int)draw_vertex_count;
    renderable_info.draw_first_vertex = (int)draw_first_vertex;

    ParticlesInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color_);
    info.radius = radius;

    scene->particles(info);
  }

  void mesh_instance(FieldInfo vbo,
                     bool has_per_vertex_color,
                     FieldInfo indices,
                     py::tuple color,
                     bool two_sided,
                     FieldInfo transforms,
                     float draw_instance_count,
                     float draw_first_instance,
                     float draw_index_count,
                     float draw_first_index,
                     float draw_vertex_count,
                     float draw_first_vertex,
                     bool show_wireframe) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.has_per_vertex_color = has_per_vertex_color;
    renderable_info.indices = indices;
    renderable_info.has_user_customized_draw = true;
    renderable_info.draw_index_count = (int)draw_index_count;
    renderable_info.draw_first_index = (int)draw_first_index;
    renderable_info.draw_vertex_count = (int)draw_vertex_count;
    renderable_info.draw_first_vertex = (int)draw_first_vertex;
    renderable_info.display_mode = show_wireframe
                                       ? taichi::lang::PolygonMode::Line
                                       : taichi::lang::PolygonMode::Fill;

    MeshInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color);
    info.two_sided = two_sided;
    if (transforms.valid) {
      info.start_instance = (int)draw_first_instance;
      info.num_instances =
          (draw_instance_count + info.start_instance) > transforms.shape[0]
              ? (transforms.shape[0] - info.start_instance)
              : (int)draw_instance_count;
    }
    info.mesh_attribute_info.mesh_attribute = transforms;
    info.mesh_attribute_info.has_attribute = transforms.valid;

    scene->mesh(info);
  }

  void point_light(py::tuple pos_, py::tuple color_) {
    glm::vec3 pos = tuple_to_vec3(pos_);
    glm::vec3 color = tuple_to_vec3(color_);
    scene->point_light(pos, color);
  }

  void ambient_light(py::tuple color_) {
    glm::vec3 color = tuple_to_vec3(color_);
    scene->ambient_light(color);
  }
};

struct PyCanvas {
  CanvasBase *canvas;  // not owned

  void set_background_color(py::tuple color_) {
    glm::vec3 color = tuple_to_vec3(color_);
    return canvas->set_background_color(color);
  }

  void set_image(FieldInfo img) {
    canvas->set_image({img});
  }

  void set_image_host_rgba8(py::array_t<uint8_t, py::array::c_style> image,
                            int width,
                            int height,
                            int row_stride_bytes,
                            bool transpose) {
    py::buffer_info buffer = image.request();
    if (row_stride_bytes == 0) {
      row_stride_bytes =
          buffer.ndim >= 2 ? static_cast<int>(buffer.strides[0]) : height * 4;
    }

    DisplayFrameInfo info;
    info.host_rgba8 = buffer.ptr;
    info.width = width;
    info.height = height;
    info.row_stride_bytes = row_stride_bytes;
    info.transpose = transpose;
    py::gil_scoped_release release;
    canvas->set_image(info);
  }

  void set_image_texture(Texture *texture) {
    canvas->set_image(texture);
  }

  void set_image_transpose(bool transpose) {
    auto *ggui_canvas = dynamic_cast<vulkan::Canvas *>(canvas);
    TI_ERROR_IF(!ggui_canvas, "Display layout requires a GGUI canvas");
    ggui_canvas->set_image_transpose(transpose);
  }

  vulkan::Canvas &display_canvas() {
    auto *value = dynamic_cast<vulkan::Canvas *>(canvas);
    TI_ERROR_IF(!value, "Display borrowing requires GGUI");
    return *value;
  }

  bool set_image_shared_cuda(FieldInfo info) {
    return display_canvas().set_image_shared_cuda(SetImageInfo{info});
  }
  void set_display_execution_domain(
      std::shared_ptr<cuda::ExecutionDomain> domain) {
    display_canvas().set_display_execution_domain(std::move(domain));
  }
  bool set_image_shared_cuda_on_domain(
      FieldInfo info,
      const std::optional<RuntimeCompletion> &producer) {
    return display_canvas().set_image_shared_cuda_on_domain(
        SetImageInfo{info}, producer.value_or(RuntimeCompletion{}));
  }

#ifdef TI_WITH_VULKAN
  void set_display_vulkan_execution_domain(
      std::shared_ptr<taichi::lang::vulkan::ExecutionDomain> domain) {
    display_canvas().set_display_vulkan_execution_domain(std::move(domain));
  }
  void prepare_vulkan_display_sources(const std::vector<FieldInfo> &sources,
                                       std::size_t capacity) {
    display_canvas().prepare_vulkan_display_sources(sources, capacity);
  }
  bool set_image_vulkan_on_domain(
      FieldInfo info, const std::optional<RuntimeCompletion> &producer) {
    return display_canvas().set_image_vulkan_on_domain(
        SetImageInfo{info}, producer.value_or(RuntimeCompletion{}));
  }
#endif

  std::shared_ptr<vulkan::DisplayCompletion> track_display_frame(
      bool writable) {
    return display_canvas().track_display_frame(writable);
  }
  void finish_display_write() {
    display_canvas().finish_display_write();
  }
  bool try_finish_display_write(
      const std::optional<RuntimeCompletion> &producer,
      bool track_source) {
    return display_canvas().try_finish_display_write(
        producer.value_or(RuntimeCompletion{}), track_source);
  }
  RuntimeCompletion record_display_source_completion() {
    return display_canvas().record_display_source_completion();
  }
  void cancel_display_frame() {
    display_canvas().cancel_display_frame();
  }
  bool repeat_display_frame() {
    return display_canvas().repeat_display_frame();
  }

  vulkan::DisplayStorage *acquire_shared_cuda_vulkan_image(
      int width,
      int height) {
    auto *ggui_canvas = dynamic_cast<vulkan::Canvas *>(canvas);
    if (ggui_canvas == nullptr) {
      return nullptr;
    }
    return ggui_canvas->acquire_shared_cuda_vulkan_image(width, height).get();
  }
  std::vector<vulkan::DisplayStorage *>
  prepare_display_pool(int width, int height, std::size_t capacity) {
    return display_canvas().prepare_display_pool(width, height, capacity);
  }

  void scene(PyScene &scene) {
    canvas->scene(scene.scene);
  }

  void scene_v2(PySceneV2 &scene) {
    canvas->scene(scene.scene);
  }

  void triangles(FieldInfo vbo,
                 FieldInfo indices,
                 bool has_per_vertex_color,
                 py::tuple color_) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.indices = indices;
    renderable_info.has_per_vertex_color = has_per_vertex_color;

    TrianglesInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color_);

    return canvas->triangles(info);
  }

  void lines(FieldInfo vbo,
             FieldInfo indices,
             bool has_per_vertex_color,
             py::tuple color_,
             float width) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.indices = indices;
    renderable_info.has_per_vertex_color = has_per_vertex_color;

    LinesInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color_);
    info.width = width;

    return canvas->lines(info);
  }

  void circles(FieldInfo vbo,
               bool has_per_vertex_color,
               bool has_per_vertex_radius,
               py::tuple color_,
               float radius) {
    RenderableInfo renderable_info;
    renderable_info.vbo = vbo;
    renderable_info.has_per_vertex_color = has_per_vertex_color;
    renderable_info.has_per_vertex_radius = has_per_vertex_radius;

    CirclesInfo info;
    info.renderable_info = renderable_info;
    info.color = tuple_to_vec3(color_);
    info.radius = radius;

    return canvas->circles(info);
  }
};

struct PyWindow {
  std::unique_ptr<WindowBase> window{nullptr};
  bool headless_display_{false};

  PyWindow(Program *prog,
           std::string name,
           py::tuple res,
           py::tuple pos,
           bool vsync,
           bool show_window,
           double fps_limit,
           std::string package_path,
           Arch ti_arch) {
    headless_display_ = !show_window;
    Arch ggui_arch = Arch::vulkan;

    if (ti_arch == Arch::metal) {
      ggui_arch = Arch::metal;
    }

    if (ggui_arch == Arch::vulkan) {
      // Verify vulkan available
      if (!lang::vulkan::is_vulkan_api_available()) {
        throw std::runtime_error("Vulkan must be available for GGUI");
      }
    }

    AppConfig config = {name,
                        res[0].cast<int>(),
                        res[1].cast<int>(),
                        pos[0].cast<int>(),
                        pos[1].cast<int>(),
                        vsync,
                        show_window,
                        fps_limit,
                        package_path,
                        ti_arch,
                        ggui_arch};

    py::gil_scoped_release release;
    window = std::make_unique<vulkan::Window>(prog, config);
  }

  py::tuple get_window_shape() {
    auto [w, h] = window->get_window_shape();
    return pybind11::make_tuple(w, h);
  }

  void configure_edge_region(std::string edge,
                             bool enabled,
                             float size,
                             float minimum_size,
                             float maximum_fraction,
                             bool resizable,
                             bool collapsible,
                             bool collapsed) {
    if (!enabled) {
      window->disable_edge_region(parse_window_edge(edge));
      return;
    }
    WindowEdgeRegionConfig config;
    config.enabled = true;
    config.size = size;
    config.minimum_size = minimum_size;
    config.maximum_fraction = maximum_fraction;
    config.resizable = resizable;
    config.collapsible = collapsible;
    config.collapsed = collapsed;
    window->configure_edge_region(parse_window_edge(edge), config);
  }

  void disable_edge_region(std::string edge) {
    window->disable_edge_region(parse_window_edge(edge));
  }

  void set_edge_region_collapsed(std::string edge, bool collapsed) {
    window->set_edge_region_collapsed(parse_window_edge(edge), collapsed);
  }

  void toggle_edge_region(std::string edge) {
    window->toggle_edge_region(parse_window_edge(edge));
  }

  void set_minimum_render_size(float width, float height) {
    window->set_minimum_render_size(width, height);
  }

  py::dict get_window_layout() const {
    const auto &snapshot = window->get_window_layout();
    const auto rect_to_dict = [](const WindowRect &rect) {
      py::dict result;
      result["x"] = rect.x0;
      result["y"] = rect.y0;
      result["width"] = rect.width();
      result["height"] = rect.height();
      return result;
    };
    const auto framebuffer_rect_to_dict =
        [](const WindowFramebufferRect &rect) {
          py::dict result;
          result["x"] = rect.x0;
          result["y"] = rect.y0;
          result["width"] = rect.width();
          result["height"] = rect.height();
          return result;
        };

    py::dict logical_regions;
    py::dict framebuffer_regions;
    for (const WindowEdge edge :
         {WindowEdge::top, WindowEdge::bottom, WindowEdge::left,
          WindowEdge::right}) {
      const auto index = window_edge_index(edge);
      logical_regions[window_edge_name(edge)] =
          rect_to_dict(snapshot.edge_regions[index]);
      framebuffer_regions[window_edge_name(edge)] =
          framebuffer_rect_to_dict(snapshot.framebuffer_edge_regions[index]);
    }

    py::dict result;
    result["logical_size"] =
        py::make_tuple(snapshot.logical_width, snapshot.logical_height);
    result["framebuffer_size"] = py::make_tuple(
        snapshot.framebuffer_width, snapshot.framebuffer_height);
    result["regions"] = logical_regions;
    result["framebuffer_regions"] = framebuffer_regions;
    result["render_viewport"] = rect_to_dict(snapshot.render_viewport);
    result["framebuffer_render_viewport"] =
        framebuffer_rect_to_dict(snapshot.framebuffer_render_viewport);
    return result;
  }

  py::tuple get_render_cursor_pos(bool clamp) {
    const auto [x, y] = window->get_render_cursor_pos(clamp);
    return py::make_tuple(x, y);
  }

  bool is_cursor_in_render_viewport() {
    return window->is_cursor_in_render_viewport();
  }

  bool is_render_input_available() {
    return window->is_render_input_available();
  }

  void write_image(const std::string &filename) {
    window->write_image(filename);
  }

  void copy_depth_buffer_to_ndarray(Ndarray *depth_arr) {
    window->copy_depth_buffer_to_ndarray(*depth_arr);
  }

  py::array_t<float> get_image_buffer() {
    uint32_t w, h;
    float *image;
    {
      // Rendering/readback can wait on a concurrent submission whose owner must
      // reacquire Python to finish. Construct Python objects only after the wait.
      py::gil_scoped_release release;
      auto &img_buffer = window->get_image_buffer(w, h);
      image = new float[w * h * 4];
      // Here we must match the numpy 3d array memory layout. Refs:
      // https://numpy.org/doc/stable/reference/arrays.ndarray.html
      for (int i = 0; i < w; i++) {
        for (int j = 0; j < h; j++) {
          auto pixel = img_buffer[j * w + i];
          for (int k = 0; k < 4; k++) {
            // must flip up-down to match the numpy array memory layout
            image[i * h * 4 + (h - j - 1) * 4 + k] = (pixel & 0xFF) / 255.0;
            pixel >>= 8;
          }
        }
      }
    }
    // Here we must pass a deconstructor to free the memory in python scope.
    // Refs:
    // https://stackoverflow.com/questions/44659924/returning-numpy-arrays-via-pybind11
    py::capsule free_imgae(image, [](void *tmp) {
      float *image = reinterpret_cast<float *>(tmp);
      delete[] image;
    });

    return py::array_t<float>(
        py::detail::any_container<ssize_t>({w, h, 4}),
        py::detail::any_container<ssize_t>(
            {sizeof(float) * h * 4, sizeof(float) * 4, sizeof(float)}),
        image, free_imgae);
  }

  bool show() {
    return window->show();
  }

  bool can_render_frame() {
    return window->can_render_frame();
  }

  void begin_offscreen_frame() {
    static_cast<vulkan::Window *>(window.get())->begin_offscreen_frame();
  }

  bool render_offscreen_frame() {
    return static_cast<vulkan::Window *>(window.get())
        ->render_offscreen_frame();
  }

  void set_offscreen_targets(Texture *color, Texture *depth) {
    static_cast<vulkan::Window *>(window.get())
        ->set_offscreen_targets(color, depth);
  }

  bool is_headless_display() const {
    return headless_display_;
  }

  void record_display_frame_accepted(uint64_t accepted_frame_bytes = 0) {
    window->record_display_frame_accepted(accepted_frame_bytes);
  }

  void record_display_frame_dropped() {
    window->record_display_frame_dropped();
  }

  py::dict get_display_stats() {
    auto stats = window->get_display_stats();
    py::dict ret;
    ret["accepted_frames"] = stats.accepted_frames;
    ret["submitted_frames"] = stats.submitted_frames;
    ret["window_submitted_frames"] = stats.window_submitted_frames;
    ret["offscreen_submitted_frames"] = stats.offscreen_submitted_frames;
    ret["dropped_frames"] = stats.dropped_frames;
    ret["reused_frames"] = stats.reused_frames;
    ret["zero_copy_render_submissions"] = stats.zero_copy_render_submissions;
    ret["display_mode"] = headless_display_ ? "offscreen" : "window";
    ret["headless"] = headless_display_;
    ret["last_accepted"] = stats.last_accepted;
    ret["last_submitted"] = stats.last_submitted;
    ret["last_window_submitted"] = stats.last_window_submitted;
    ret["last_offscreen_submitted"] = stats.last_offscreen_submitted;
    ret["last_dropped"] = stats.last_dropped;
    ret["last_reused"] = stats.last_reused;
    ret["last_render_zero_copy"] = stats.last_render_zero_copy;
    return ret;
  }

  void reset_display_stats() {
    window->reset_display_stats();
  }

  WindowBase &input_window() {
    if (!window) {
      throw std::runtime_error("Display window is closed");
    }
    return *window;
  }

  bool is_pressed(std::string button) {
    return input_window().is_pressed(button);
  }

  bool is_running() {
    return window->is_running();
  }

  void set_is_running(bool value) {
    return window->set_is_running(value);
  }

  void poll_events() {
    window->poll_events();
  }

  InputEvent current_event;

  void set_input_events(bool text, bool repeat) {
    input_window().set_input_events(text, repeat);
  }

  std::vector<InputEvent> get_events(EventType tag, bool poll = true) {
    return input_window().get_input_events(tag, poll, false);
  }

  bool get_event(EventType tag, bool poll = true) {
    auto next = input_window().get_input_events(tag, poll, true);
    if (next.empty()) {
      return false;
    }
    current_event = std::move(next.front());
    return true;
  }

  InputEvent get_current_event() {
    return current_event;
  }

  void set_current_event(const InputEvent &event) {
    current_event = event;
  }

  PyCanvas get_canvas() {
    PyCanvas canvas = {window->get_canvas()};
    return canvas;
  }

  PySceneV2 get_scene() {
    PySceneV2 scene = {window->get_scene()};
    return scene;
  }

  PyGui gui() {
    PyGui gui = {window->gui()};
    return gui;
  }

  // this is so that the GUI class does not need to use any pybind related stuff
  py::tuple get_scroll_delta() {
    auto [x, y] = input_window().get_scroll_delta();
    return py::make_tuple(x, y);
  }

  py::tuple py_get_cursor_pos() {
    auto pos = window->get_cursor_pos();
    float x = std::get<0>(pos);
    float y = std::get<1>(pos);
    return py::make_tuple(x, y);
  }

  void destroy() {
    if (window) {
      window.reset();
    }
  }
};

void export_ggui(py::module &m) {
  m.attr("GGUI_AVAILABLE") = py::bool_(true);

  py::class_<PyWindow>(m, "PyWindow")
      .def(py::init<Program *, std::string, py::tuple, py::tuple, bool, bool,
                    double, std::string, Arch>())
      .def("get_canvas", &PyWindow::get_canvas)
      .def("get_scene", &PyWindow::get_scene)
      .def("show", &PyWindow::show,
           py::call_guard<py::gil_scoped_release>())
      .def("can_render_frame", &PyWindow::can_render_frame)
      .def("_begin_offscreen_frame", &PyWindow::begin_offscreen_frame)
      .def("_render_offscreen_frame", &PyWindow::render_offscreen_frame,
           py::call_guard<py::gil_scoped_release>())
      .def("_set_offscreen_targets", &PyWindow::set_offscreen_targets,
           py::call_guard<py::gil_scoped_release>())
      .def("is_headless_display", &PyWindow::is_headless_display)
      .def("record_display_frame_accepted",
           &PyWindow::record_display_frame_accepted,
           py::arg("accepted_frame_bytes") = 0)
      .def("record_display_frame_dropped",
           &PyWindow::record_display_frame_dropped)
      .def("get_display_stats", &PyWindow::get_display_stats)
      .def("reset_display_stats", &PyWindow::reset_display_stats)
      .def("get_window_shape", &PyWindow::get_window_shape)
      .def("configure_edge_region", &PyWindow::configure_edge_region,
           py::arg("edge"), py::arg("enabled") = true,
           py::arg("size") = 240.0f, py::arg("minimum_size") = 120.0f,
           py::arg("maximum_fraction") = 0.5f,
           py::arg("resizable") = true, py::arg("collapsible") = true,
           py::arg("collapsed") = false)
      .def("disable_edge_region", &PyWindow::disable_edge_region)
      .def("set_edge_region_collapsed",
           &PyWindow::set_edge_region_collapsed)
      .def("toggle_edge_region", &PyWindow::toggle_edge_region)
      .def("set_minimum_render_size", &PyWindow::set_minimum_render_size)
      .def("get_window_layout", &PyWindow::get_window_layout)
      .def("write_image", &PyWindow::write_image,
           py::call_guard<py::gil_scoped_release>())
      .def("copy_depth_buffer_to_ndarray",
           &PyWindow::copy_depth_buffer_to_ndarray,
           py::call_guard<py::gil_scoped_release>())
      .def("get_image_buffer_as_numpy", &PyWindow::get_image_buffer)
      .def("is_pressed", &PyWindow::is_pressed)
      .def("set_input_events", &PyWindow::set_input_events)
      .def("get_cursor_pos", &PyWindow::py_get_cursor_pos)
      .def("get_scroll_delta", &PyWindow::get_scroll_delta)
      .def("get_render_cursor_pos", &PyWindow::get_render_cursor_pos,
           py::arg("clamp") = false)
      .def("is_cursor_in_render_viewport",
           &PyWindow::is_cursor_in_render_viewport)
      // GUI preparation acquires the shared Vulkan Program submission
      // guard, also reachable through a resize callback while polling.
      // A borrowed Runtime may need the GIL to leave its submission scope.
      .def("is_render_input_available",
           &PyWindow::is_render_input_available,
           py::call_guard<py::gil_scoped_release>())
      .def("is_running", &PyWindow::is_running)
      .def("set_is_running", &PyWindow::set_is_running)
      .def("poll_events", &PyWindow::poll_events,
           py::call_guard<py::gil_scoped_release>())
      .def("get_event", &PyWindow::get_event, py::arg("event_type"),
           py::arg("poll") = true, py::call_guard<py::gil_scoped_release>())
      .def("get_events", &PyWindow::get_events, py::arg("event_type"),
           py::arg("poll") = true, py::call_guard<py::gil_scoped_release>())
      .def("get_current_event", &PyWindow::get_current_event)
      .def("set_current_event", &PyWindow::set_current_event)
      .def("destroy", &PyWindow::destroy,
           py::call_guard<py::gil_scoped_release>())
      .def("GUI", &PyWindow::gui, py::call_guard<py::gil_scoped_release>());

  py::class_<vulkan::DisplayStorage, std::shared_ptr<vulkan::DisplayStorage>>(
      m, "_DisplayStorage")
      .def_property_readonly("description", &vulkan::DisplayStorage::description,
                             py::return_value_policy::copy)
      .def_property_readonly("identity", &vulkan::DisplayStorage::identity)
      .def_property_readonly("width", &vulkan::DisplayStorage::width)
      .def_property_readonly("height", &vulkan::DisplayStorage::height);

  // Preserve the existing private Python type for the only current backend.
  py::class_<vulkan::SharedCudaVulkanImage, vulkan::DisplayStorage,
             std::shared_ptr<vulkan::SharedCudaVulkanImage>>(
      m, "_SharedCudaVulkanImage");

  py::class_<vulkan::DisplayCompletion,
             std::shared_ptr<vulkan::DisplayCompletion>>(m,
                                                         "_DisplayCompletion")
      .def("done", &vulkan::DisplayCompletion::done)
      .def("wait", &vulkan::DisplayCompletion::wait,
           py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("status", &vulkan::DisplayCompletion::status);

  py::class_<PyCanvas>(m, "PyCanvas")
      .def("set_background_color", &PyCanvas::set_background_color)
      .def("set_image", &PyCanvas::set_image,
           py::call_guard<py::gil_scoped_release>())
      .def("set_image_host_rgba8", &PyCanvas::set_image_host_rgba8)
      .def("set_image_texture", &PyCanvas::set_image_texture,
           py::call_guard<py::gil_scoped_release>())
      .def("_set_image_transpose", &PyCanvas::set_image_transpose)
      .def("_set_image_shared_cuda", &PyCanvas::set_image_shared_cuda,
           py::call_guard<py::gil_scoped_release>())
#ifdef TI_WITH_CUDA
      .def("_set_display_execution_domain",
           &PyCanvas::set_display_execution_domain,
           py::call_guard<py::gil_scoped_release>())
#endif
#ifdef TI_WITH_VULKAN
      .def("_set_display_vulkan_execution_domain",
           &PyCanvas::set_display_vulkan_execution_domain,
           py::call_guard<py::gil_scoped_release>())
      .def("_prepare_vulkan_display_sources",
           &PyCanvas::prepare_vulkan_display_sources,
           py::call_guard<py::gil_scoped_release>())
      .def("_set_image_vulkan_on_domain", &PyCanvas::set_image_vulkan_on_domain,
           py::call_guard<py::gil_scoped_release>())
#endif
      .def("_set_image_shared_cuda_on_domain",
           &PyCanvas::set_image_shared_cuda_on_domain,
           py::call_guard<py::gil_scoped_release>())
      .def("_track_display_frame", &PyCanvas::track_display_frame,
           py::arg("writable") = false)
      .def("_finish_display_write", &PyCanvas::finish_display_write,
           py::call_guard<py::gil_scoped_release>())
      .def("_try_finish_display_write", &PyCanvas::try_finish_display_write,
           py::call_guard<py::gil_scoped_release>())
      .def("_record_display_source_completion",
           &PyCanvas::record_display_source_completion,
           py::call_guard<py::gil_scoped_release>())
      .def("_cancel_display_frame", &PyCanvas::cancel_display_frame,
           py::call_guard<py::gil_scoped_release>())
      .def("_repeat_display_frame", &PyCanvas::repeat_display_frame,
           py::call_guard<py::gil_scoped_release>())
      .def("_acquire_shared_cuda_vulkan_image",
           &PyCanvas::acquire_shared_cuda_vulkan_image,
           py::return_value_policy::reference,
           py::call_guard<py::gil_scoped_release>())
      .def("_prepare_display_pool", &PyCanvas::prepare_display_pool,
           py::return_value_policy::reference,
           py::call_guard<py::gil_scoped_release>())
      .def("triangles", &PyCanvas::triangles)
      .def("lines", &PyCanvas::lines)
      .def("circles", &PyCanvas::circles)
      .def("scene", &PyCanvas::scene)
      .def("scene_v2", &PyCanvas::scene_v2);

  py::class_<PyGui>(m, "PyGui")
      .def("set_font_scale", &PyGui::set_font_scale)
      .def("set_font_scale_from_window_height",
           &PyGui::set_font_scale_from_window_height,
           py::arg("reference_height"), py::arg("reference_scale") = 1.0f)
      .def("get_font_scale", &PyGui::get_font_scale)
      .def("set_font_size", &PyGui::set_font_size)
      .def("set_font_size_from_window_height",
           &PyGui::set_font_size_from_window_height,
           py::arg("reference_height"), py::arg("reference_size") = 16.0f,
           py::arg("minimum_size") = 12.0f, py::arg("maximum_size") = 24.0f)
      .def("get_font_size", &PyGui::get_font_size)
      .def("set_font_zoom", &PyGui::set_font_zoom)
      .def("adjust_font_zoom", &PyGui::adjust_font_zoom)
      .def("reset_font_zoom", &PyGui::reset_font_zoom)
      .def("get_font_zoom", &PyGui::get_font_zoom)
      .def("set_font_shortcuts_enabled",
           &PyGui::set_font_shortcuts_enabled)
      .def("begin", &PyGui::begin)
      .def("begin_auto", &PyGui::begin_auto)
      .def("begin_collapsible_section", &PyGui::begin_collapsible_section,
           py::arg("name"), py::arg("default_open") = true)
      .def("end_collapsible_section", &PyGui::end_collapsible_section)
      .def("begin_edge_region", &PyGui::begin_edge_region)
      .def("end_edge_region", &PyGui::end_edge_region)
      .def("end", &PyGui::end)
      .def("text", &PyGui::text)
      .def("text_colored", &PyGui::text_colored)
      .def("checkbox", &PyGui::checkbox)
      .def("slider_int", &PyGui::slider_int)
      .def("slider_float", &PyGui::slider_float)
      .def("color_edit_3", &PyGui::color_edit_3)
      .def("button", &PyGui::button);

  py::class_<PyScene>(m, "PyScene")
      .def(py::init<>())
      .def("set_camera", &PyScene::set_camera)
      .def("lines", &PyScene::lines)
      .def("mesh", &PyScene::mesh)
      .def("particles", &PyScene::particles)
      .def("mesh_instance", &PyScene::mesh_instance)
      .def("point_light", &PyScene::point_light)
      .def("ambient_light", &PyScene::ambient_light);

  py::class_<PySceneV2>(m, "PySceneV2")
      .def("set_camera", &PySceneV2::set_camera)
      .def("_raster_ambient_light", &PySceneV2::raster_ambient_light)
      .def("lines", &PySceneV2::lines)
      .def("mesh", &PySceneV2::mesh)
      .def("particles", &PySceneV2::particles)
      .def("mesh_instance", &PySceneV2::mesh_instance)
      .def("point_light", &PySceneV2::point_light)
      .def("ambient_light", &PySceneV2::ambient_light);

  py::class_<PyCamera>(m, "PyCamera")
      .def(py::init<>())
      .def("lookat", &PyCamera::lookat)
      .def("position", &PyCamera::position)
      .def("up", &PyCamera::up)
      .def("projection_mode", &PyCamera::projection_mode)
      .def("fov", &PyCamera::fov)
      .def("left", &PyCamera::left)
      .def("right", &PyCamera::right)
      .def("top", &PyCamera::top)
      .def("bottom", &PyCamera::bottom)
      .def("z_near", &PyCamera::z_near)
      .def("z_far", &PyCamera::z_far)
      .def("get_view_matrix", &PyCamera::get_view_matrix)
      .def("get_projection_matrix", &PyCamera::get_projection_matrix)
      .def("_raster_scene_uniforms", &PyCamera::raster_scene_uniforms);

  m.def("_raster_mesh_uniforms",
        [](py::tuple color, bool per_vertex_color, bool two_sided,
           bool has_attribute) {
          return raster_uniform_bytes(make_raster_mesh_uniforms(
              tuple_to_vec3(color), per_vertex_color, two_sided, has_attribute));
        });
  m.def("_raster_particle_uniforms",
        [](py::tuple color, bool per_vertex_color, bool per_vertex_radius,
           float radius) {
          return raster_uniform_bytes(make_raster_particle_uniforms(
              tuple_to_vec3(color), per_vertex_color, per_vertex_radius, radius));
        });
  m.def("_raster_line_uniforms",
        [](py::tuple color, float width, uint32_t height, bool per_vertex_color,
           uint64_t first_vertex, uint64_t first_index, uint64_t num_vertices,
           bool indexed) {
          return raster_uniform_bytes(make_raster_line_uniforms(
              tuple_to_vec3(color), width, height, per_vertex_color, first_vertex,
              first_index, num_vertices, indexed));
        });
  m.def("_raster_point_light", [](py::tuple position, py::tuple color) {
    return raster_uniform_bytes(
        make_raster_point_light(tuple_to_vec3(position), tuple_to_vec3(color)));
  });

  py::class_<InputEvent>(m, "Event")
      .def_readwrite("key", &InputEvent::key)
      .def_readonly("code", &InputEvent::code)
      .def_readonly("scancode", &InputEvent::scancode)
      .def_readonly("modifiers", &InputEvent::modifiers)
      .def_property_readonly("device", [](const InputEvent &event) {
        return event.mouse ? "mouse" : "keyboard";
      })
      .def_property_readonly("type", [](const InputEvent &event) {
        switch (event.tag) {
          case EventType::Press:
            return "Press";
          case EventType::Release:
            return "Release";
          case EventType::Repeat:
            return "Repeat";
          case EventType::Text:
            return "Text";
          default:
            return "Any";
        }
      })
      .def_property_readonly("text", [](const InputEvent &event) {
        return event.tag == EventType::Text ? std::u32string(1, event.codepoint)
                                            : std::u32string();
      });

  py::class_<FieldInfo>(m, "FieldInfo")
      .def(py::init<>())
      .def_property("valid", &FieldInfo::get_valid, &FieldInfo::set_valid)
      .def_property("num_elements", &FieldInfo::get_num_elements,
                    &FieldInfo::set_num_elements)
      .def_property("shape", &FieldInfo::get_shape, &FieldInfo::set_shape)
      .def_property("field_source", &FieldInfo::get_field_source,
                    &FieldInfo::set_field_source)
      .def_property("dtype", &FieldInfo::get_dtype, &FieldInfo::set_dtype)
      .def_property("dev_alloc", &FieldInfo::get_dev_alloc,
                    &FieldInfo::set_dev_alloc)
      .def("bind_runtime_ndarray", &FieldInfo::bind_runtime_ndarray);

  py::enum_<EventType>(m, "EventType")
      .value("Any", EventType::Any)
      .value("Press", EventType::Press)
      .value("Release", EventType::Release)
      .value("Repeat", EventType::Repeat)
      .value("Text", EventType::Text)
      .export_values();

  py::enum_<FieldSource>(m, "FieldSource")
      .value("TaichiNDarray", FieldSource::TaichiNDarray)
      .value("HostMappedPtr", FieldSource::HostMappedPtr)
      .export_values();

  py::enum_<ProjectionMode>(m, "ProjectionMode")
      .value("Perspective", ProjectionMode::Perspective)
      .value("Orthogonal", ProjectionMode::Orthogonal)
      .export_values();

  py::enum_<taichi::lang::PolygonMode>(m, "DisplayMode")
      .value("Fill", taichi::lang::PolygonMode::Fill)
      .value("Line", taichi::lang::PolygonMode::Line)
      .value("Point", taichi::lang::PolygonMode::Point)
      .export_values();
}

}  // namespace taichi::ui

namespace taichi {

void export_ggui(py::module &m) {
  export_cpu_display_packing(m);
  ui::export_ggui(m);
}

}  // namespace taichi

#else

namespace taichi {

void export_ggui(py::module &m) {
  export_cpu_display_packing(m);
  m.attr("GGUI_AVAILABLE") = py::bool_(false);
}

}  // namespace taichi

#endif
