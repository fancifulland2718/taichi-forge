/*******************************************************************************
    Copyright (c) The Taichi Authors (2016- ). All Rights Reserved.
    The use of this software is governed by the LICENSE file.
*******************************************************************************/

#include <cstdlib>

#include "taichi/rhi/metal/metal_api.h"
#include "taichi/runtime/gfx/runtime.h"
#include "taichi/rhi/dx/dx_api.h"
#include "taichi/common/core.h"
#include "taichi/common/interface.h"
#include "taichi/common/task.h"
#include "taichi/math/math.h"
#include "taichi/platform/cuda/detect_cuda.h"
#include "taichi/program/py_print_buffer.h"
#include "taichi/program/program.h"
#include "taichi/python/exception.h"
#include "taichi/python/export.h"
#include "taichi/python/memory_usage_monitor.h"
#include "taichi/rhi/common/host_memory_pool.h"
#include "taichi/rhi/llvm/device_memory_pool.h"
#include "taichi/system/benchmark.h"
#include "taichi/system/hacked_signal_handler.h"
#include "taichi/system/profiler.h"
#include "taichi/util/offline_cache.h"
#if defined(TI_WITH_CUDA)
#include "taichi/rhi/cuda/cuda_driver.h"
#include "taichi/rhi/cuda/primitives/graph_ptx.h"
#include "taichi/rhi/cuda/primitives/solver_ptx.h"
#ifdef WIN32
#include "taichi/platform/windows/windows.h"
#else
#include <dlfcn.h>
#endif
#endif

#include "taichi/platform/amdgpu/detect_amdgpu.h"
#if defined(TI_WITH_AMDGPU)
#include "taichi/rhi/amdgpu/amdgpu_driver.h"
#endif

#ifdef TI_WITH_VULKAN
#include "taichi/rhi/vulkan/vulkan_loader.h"
#include "taichi/rhi/vulkan/shader_specialization.h"
#endif

#ifdef TI_WITH_OPENGL
#include "taichi/rhi/opengl/opengl_api.h"
#endif

#ifdef TI_WITH_DX12
#include "taichi/rhi/dx12/dx12_api.h"
#endif

namespace taichi {

namespace {

#if defined(TI_WITH_CUDA)
class TransientExternalLibrary {
 public:
  explicit TransientExternalLibrary(const std::string &path) {
#ifdef WIN32
    handle_ = LoadLibraryA(path.c_str());
#else
    handle_ = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
#endif
  }

  TransientExternalLibrary(const TransientExternalLibrary &) = delete;
  TransientExternalLibrary &operator=(const TransientExternalLibrary &) =
      delete;

  ~TransientExternalLibrary() {
#ifdef WIN32
    if (handle_ != nullptr) {
      FreeLibrary(handle_);
    }
#else
    if (handle_ != nullptr) {
      dlclose(handle_);
    }
#endif
  }

  bool loaded() const {
    return handle_ != nullptr;
  }

  void *load_function_optional(const std::string &name) const {
    if (handle_ == nullptr) {
      return nullptr;
    }
#ifdef WIN32
    return reinterpret_cast<void *>(GetProcAddress(handle_, name.c_str()));
#else
    dlerror();
    void *symbol = dlsym(handle_, name.c_str());
    return dlerror() == nullptr ? symbol : nullptr;
#endif
  }

 private:
#ifdef WIN32
  HMODULE handle_{nullptr};
#else
  void *handle_{nullptr};
#endif
};

bool external_library_is_loaded(const std::string &path) {
#ifdef WIN32
  return GetModuleHandleA(path.c_str()) != nullptr;
#else
  void *handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
  if (handle == nullptr) {
    return false;
  }
  dlclose(handle);
  return true;
#endif
}

std::vector<std::string> cuda_external_library_candidates(
    const std::string &library_name,
    const std::vector<int> &versions) {
  std::vector<std::string> candidates;
  const auto append_unique = [&](const std::string &candidate) {
    if (std::find(candidates.begin(), candidates.end(), candidate) ==
        candidates.end()) {
      candidates.push_back(candidate);
    }
  };
  for (const int version : versions) {
    if (version <= 0) {
      continue;
    }
#ifdef WIN32
    append_unique(library_name + "64_" + std::to_string(version) + ".dll");
#else
    append_unique("lib" + library_name + ".so." + std::to_string(version));
#endif
  }
#ifndef WIN32
  append_unique("lib" + library_name + ".so");
#endif
  return candidates;
}

py::dict probe_cuda_external_library(const std::string &provider_id,
                                     const std::string &library_path) {
  if (provider_id != "cublas" && provider_id != "cusparse" &&
      provider_id != "cufft") {
    throw std::invalid_argument("unsupported CUDA external provider: " +
                                provider_id);
  }

  py::dict result;
  py::dict native_facts;
  result["provider_id"] = provider_id;
  result["external_component_probed"] = false;
  result["discovery"] = "missing";
  result["unavailable_reason"] = "cuda_driver_not_loaded";
  result["provider_abi"] = py::none();
  result["provider_version"] = py::none();
  result["last_error"] = py::none();
  result["failure_scope"] = py::none();
  native_facts["probe_policy"] = "explicit_transient_load";
  native_facts["provider_enablement_changed"] = false;
  native_facts["provider_selection_changed"] = false;
  native_facts["execution_qualified"] = false;
  native_facts["execution_qualification_policy"] = "first_operation";

  auto &cuda_driver = lang::CUDADriver::get_instance_without_context();
  if (!cuda_driver.detected()) {
    result["native_facts"] = std::move(native_facts);
    return result;
  }

  const int cuda_major = cuda_driver.get_version_major();
  const int cuda_driver_api_version =
      cuda_major * 1000 + cuda_driver.get_version_minor() * 10;
  native_facts["cuda_driver_api_version"] = cuda_driver_api_version;
  std::string library_name;
  const char *configured_path = nullptr;
  std::vector<int> versions;
  std::string provider_abi;
  std::vector<std::string> required_symbols;
  std::vector<std::string> optional_symbols;
  if (provider_id == "cublas") {
    library_name = "cublas";
    configured_path = std::getenv("TI_CUBLAS_LIBRARY_PATH");
    versions = {cuda_major, cuda_major - 1, 11, 10};
    provider_abi = "cublas-dynamic-symbols-v1";
    required_symbols = {"cublasCreate_v2", "cublasDestroy_v2",
                        "cublasSetPointerMode_v2", "cublasSetStream_v2",
                        "cublasSgemm_v2"};
    optional_symbols = {"cublasGetProperty", "cublasGetVersion_v2",
                        "cublasSetWorkspace_v2", "cublasSetWorkspace"};
    native_facts["operation_contract"] = "gemm_f32";
  } else if (provider_id == "cusparse") {
    library_name = "cusparse";
    configured_path = std::getenv("TI_CUSPARSE_LIBRARY_PATH");
    versions = {cuda_major, cuda_major - 1};
    provider_abi = "cusparse-dynamic-symbols-v1";
    required_symbols = {
        "cusparseCreate",          "cusparseDestroy",
        "cusparseSetStream",       "cusparseGetStream",
        "cusparseCreateCsr",       "cusparseDestroySpMat",
        "cusparseCreateDnVec",     "cusparseDestroyDnVec",
        "cusparseSpMV_bufferSize", "cusparseSpMV"};
    optional_symbols = {"cusparseGetProperty",
                        "cusparseCreateBsr",
                        "cusparseSpMV_preprocess",
                        "cusparseCreateDnMat",
                        "cusparseDestroyDnMat",
                        "cusparseDnMatSetValues",
                        "cusparseSpMM_bufferSize",
                        "cusparseSpMM_preprocess",
                        "cusparseSpMM",
                        "cusparseDnVecSetValues",
                        "cusparseSpMatSetAttribute",
                        "cusparseSpSV_createDescr",
                        "cusparseSpSV_destroyDescr",
                        "cusparseSpSV_bufferSize",
                        "cusparseSpSV_analysis",
                        "cusparseSpSV_solve",
                        "cusparseSpSV_updateMatrix",
                        "cusparseSpSM_createDescr",
                        "cusparseSpSM_destroyDescr",
                        "cusparseSpSM_bufferSize",
                        "cusparseSpSM_analysis",
                        "cusparseSpSM_solve",
                        "cusparseSpSM_updateMatrix"};
    native_facts["operation_contract"] =
        "spmv_f32+optional_spmm_f32+spsv_f32+spsm_f32";
  } else if (provider_id == "cufft") {
    library_name = "cufft";
    versions = {cuda_major, cuda_major - 1, 12, 11, 10};
    provider_abi = "cufft-plan-many-dynamic-symbols-v3";
#define PER_CUFFT_FUNCTION(name, symbol_name, ...) \
  required_symbols.emplace_back(#symbol_name)
#include "taichi/rhi/cuda/cufft_functions.inc.h"
#undef PER_CUFFT_FUNCTION
    native_facts["operation_contract"] = "plan_many_f32";
    native_facts["transitive_dependency_check"] =
        "deferred_to_plan_creation";
    native_facts["workspace_allocation_check"] = "deferred_to_plan_creation";
  }

  const auto candidates = configured_path && *configured_path
                              ? std::vector<std::string>{configured_path}
                              : cuda_external_library_candidates(library_name, versions);
  (void)library_path;
  std::unique_ptr<TransientExternalLibrary> loader;
  std::string selected_candidate;
  bool library_loaded_before = false;
  for (const auto &candidate : candidates) {
    const bool candidate_loaded_before = external_library_is_loaded(candidate);
    auto candidate_loader =
        std::make_unique<TransientExternalLibrary>(candidate);
    if (candidate_loader->loaded()) {
      selected_candidate = candidate;
      library_loaded_before = candidate_loaded_before;
      loader = std::move(candidate_loader);
      break;
    }
  }
  native_facts["library_candidates"] = candidates;
  if (!loader) {
    result["external_component_probed"] = true;
    result["unavailable_reason"] = "external_library_not_found";
    native_facts["library_loaded_transiently"] = false;
    result["native_facts"] = std::move(native_facts);
    return result;
  }

  native_facts["library_loaded_transiently"] = true;
  native_facts["library_candidate"] = selected_candidate;
  native_facts["library_loaded_before"] = library_loaded_before;
  native_facts["required_symbol_count"] = required_symbols.size();
  std::vector<std::string> missing_required_symbols;
  for (const auto &symbol : required_symbols) {
    if (loader->load_function_optional(symbol) == nullptr) {
      missing_required_symbols.push_back(symbol);
    }
  }
  native_facts["missing_required_symbols"] = missing_required_symbols;

  py::dict optional_symbol_facts;
  for (const auto &symbol : optional_symbols) {
    optional_symbol_facts[py::str(symbol)] =
        loader->load_function_optional(symbol) != nullptr;
  }
  native_facts["optional_symbols"] = std::move(optional_symbol_facts);
  result["external_component_probed"] = true;
  result["provider_abi"] = provider_abi;

  if (!missing_required_symbols.empty()) {
    result["discovery"] = "incompatible";
    result["unavailable_reason"] = "required_provider_symbol_missing";
    result["last_error"] =
        "required provider symbol missing: " + missing_required_symbols.front();
    result["failure_scope"] = "provider";
    loader.reset();
    native_facts["library_loaded_after"] =
        external_library_is_loaded(selected_candidate);
    result["native_facts"] = std::move(native_facts);
    return result;
  }

  int version_major = -1;
  int version_minor = -1;
  int version_patch = -1;
  bool version_query_succeeded = false;
  if (provider_id == "cublas") {
    auto *symbol = loader->load_function_optional("cublasGetProperty");
    if (symbol != nullptr) {
      using GetProperty = int (*)(int, int *);
      auto get_property = reinterpret_cast<GetProperty>(symbol);
      version_query_succeeded = get_property(0, &version_major) == 0 &&
                                get_property(1, &version_minor) == 0 &&
                                get_property(2, &version_patch) == 0;
    }
  } else if (provider_id == "cusparse") {
    auto *symbol = loader->load_function_optional("cusparseGetProperty");
    if (symbol != nullptr) {
      using GetProperty = int (*)(int, int *);
      auto get_property = reinterpret_cast<GetProperty>(symbol);
      version_query_succeeded = get_property(0, &version_major) == 0 &&
                                get_property(1, &version_minor) == 0 &&
                                get_property(2, &version_patch) == 0;
    }
  } else if (provider_id == "cufft") {
    auto *symbol = loader->load_function_optional("cufftGetVersion");
    if (symbol != nullptr) {
      using GetVersion = int (*)(int *);
      int version = 0;
      version_query_succeeded =
          reinterpret_cast<GetVersion>(symbol)(&version) == 0;
      if (version_query_succeeded) {
        version_major = version / 1000;
        version_minor = (version % 1000) / 100;
        version_patch = version % 100;
      }
    }
  }
  if (provider_id == "cusparse") {
    const auto has_symbol = [&](const char *symbol) {
      return loader->load_function_optional(symbol) != nullptr;
    };
    native_facts["spmm_f32_available"] =
        has_symbol("cusparseCreateDnMat") &&
        has_symbol("cusparseDestroyDnMat") &&
        has_symbol("cusparseDnMatSetValues") &&
        has_symbol("cusparseSpMM_bufferSize") && has_symbol("cusparseSpMM");
    native_facts["spmm_preprocess_available"] =
        has_symbol("cusparseSpMM_preprocess");
    const bool triangular_common =
        has_symbol("cusparseSpMatSetAttribute");
    const bool spsv_f32_available =
        triangular_common && has_symbol("cusparseDnVecSetValues") &&
        has_symbol("cusparseSpSV_createDescr") &&
        has_symbol("cusparseSpSV_destroyDescr") &&
        has_symbol("cusparseSpSV_bufferSize") &&
        has_symbol("cusparseSpSV_analysis") &&
        has_symbol("cusparseSpSV_solve");
    const bool spsm_f32_available =
        triangular_common && has_symbol("cusparseCreateDnMat") &&
        has_symbol("cusparseDestroyDnMat") &&
        has_symbol("cusparseDnMatSetValues") &&
        has_symbol("cusparseSpSM_createDescr") &&
        has_symbol("cusparseSpSM_destroyDescr") &&
        has_symbol("cusparseSpSM_bufferSize") &&
        has_symbol("cusparseSpSM_analysis") &&
        has_symbol("cusparseSpSM_solve");
    native_facts["spsv_f32_available"] = spsv_f32_available;
    native_facts["spsm_f32_available"] = spsm_f32_available;
    native_facts["spsv_value_update_available"] =
        spsv_f32_available && has_symbol("cusparseSpSV_updateMatrix");
    native_facts["spsm_value_update_available"] =
        spsm_f32_available && has_symbol("cusparseSpSM_updateMatrix");
    native_facts["triangular_value_update_available"] =
        spsv_f32_available && spsm_f32_available &&
        has_symbol("cusparseSpSV_updateMatrix") &&
        has_symbol("cusparseSpSM_updateMatrix");
  }
  native_facts["version_query_succeeded"] = version_query_succeeded;
  if (version_query_succeeded) {
    result["provider_version"] =
        fmt::format("{}.{}.{}", version_major, version_minor, version_patch);
  }
  native_facts["provider_fingerprint"] = fmt::format(
      "{}:{}:{}", provider_abi, selected_candidate,
      version_query_succeeded
          ? fmt::format("{}.{}.{}", version_major, version_minor,
                        version_patch)
          : "unknown");
  result["discovery"] = "available";
  result["unavailable_reason"] = "none";
  loader.reset();
  native_facts["library_loaded_after"] =
      external_library_is_loaded(selected_candidate);
  result["native_facts"] = std::move(native_facts);
  return result;
}

py::dict cuda_external_library_status(const std::string &provider_id) {
  if (provider_id != "cublas" && provider_id != "cusparse" &&
      provider_id != "cufft") {
    throw std::invalid_argument("unsupported CUDA external provider: " +
                                provider_id);
  }

  py::dict result;
  py::dict native_facts;
  result["provider_id"] = provider_id;
  result["library_loaded"] = false;
  result["provider_abi"] = py::none();
  result["provider_version"] = py::none();
  native_facts["status_policy"] = "passive_existing_loader";
  native_facts["external_component_probed"] = false;
  native_facts["provider_enablement_changed"] = false;
  native_facts["provider_selection_changed"] = false;

  if (provider_id == "cublas") {
    auto &driver = lang::CUBLASDriver::get_instance();
    const bool loaded = driver.is_loaded();
    result["library_loaded"] = loaded;
    result["provider_abi"] = "cublas-dynamic-symbols-v1";
    const auto capabilities = driver.capabilities();
    native_facts["library_candidate"] = driver.loaded_library_name();
    native_facts["gemm_f32_available"] =
        loaded && capabilities.gemm_f32_available;
    native_facts["workspace_symbol_loaded"] =
        loaded && driver.cubSetWorkspace.available();
    if (loaded && capabilities.library_version_major >= 0 &&
        capabilities.library_version_minor >= 0 &&
        capabilities.library_version_patch >= 0) {
      result["provider_version"] =
          fmt::format("{}.{}.{}", capabilities.library_version_major,
                      capabilities.library_version_minor,
                      capabilities.library_version_patch);
    }
  } else if (provider_id == "cusparse") {
    auto &driver = lang::CUSPARSEDriver::get_instance();
    const bool loaded = driver.is_loaded();
    result["library_loaded"] = loaded;
    result["provider_abi"] = "cusparse-dynamic-symbols-v1";
    native_facts["library_candidate"] = driver.loaded_library_name();
    const auto capabilities = driver.capabilities();
    native_facts["bsr_descriptor_available"] =
        loaded && capabilities.bsr_descriptor_available;
    native_facts["generic_bsr_spmv_available"] =
        loaded && capabilities.generic_bsr_spmv_available;
    native_facts["spmv_preprocess_available"] =
        loaded && capabilities.spmv_preprocess_available;
    native_facts["scalar_spmv_available"] =
        loaded && capabilities.scalar_spmv_available;
    native_facts["spmm_f32_available"] =
        loaded && capabilities.spmm_f32_available;
    native_facts["spmm_preprocess_available"] =
        loaded && capabilities.spmm_preprocess_available;
    native_facts["spsv_f32_available"] =
        loaded && capabilities.spsv_f32_available;
    native_facts["spsm_f32_available"] =
        loaded && capabilities.spsm_f32_available;
    native_facts["spsv_value_update_available"] =
        loaded && capabilities.spsv_value_update_available;
    native_facts["spsm_value_update_available"] =
        loaded && capabilities.spsm_value_update_available;
    native_facts["triangular_value_update_available"] =
        loaded && capabilities.triangular_value_update_available;
    if (loaded && capabilities.library_version_major >= 0 &&
        capabilities.library_version_minor >= 0 &&
        capabilities.library_version_patch >= 0) {
      result["provider_version"] =
          fmt::format("{}.{}.{}", capabilities.library_version_major,
                      capabilities.library_version_minor,
                      capabilities.library_version_patch);
    }
  } else if (provider_id == "cufft") {
    auto &driver = lang::CUFFTDriver::get_instance();
    const bool loaded = driver.is_loaded();
    result["library_loaded"] = loaded;
    result["provider_abi"] = "cufft-plan-many-dynamic-symbols-v3";
    native_facts["library_candidate"] = driver.loaded_library_name();
    const int version = driver.capabilities().library_version;
    if (loaded && version > 0) {
      result["provider_version"] =
          fmt::format("{}.{}.{}", version / 1000,
                      (version % 1000) / 100, version % 100);
    }
  }
  result["native_facts"] = std::move(native_facts);
  return result;
}
#endif

}  // namespace

void test_raise_error() {
  raise_assertion_failure_in_python("Just a test.");
}

void print_all_units() {
  std::vector<std::string> names;
  auto interfaces = InterfaceHolder::get_instance()->interfaces;
  for (auto &kv : interfaces) {
    names.push_back(kv.first);
  }
  std::sort(names.begin(), names.end());
  int all_units = 0;
  for (auto &interface_name : names) {
    auto impls = interfaces[interface_name]->get_implementation_names();
    std::cout << " * " << interface_name << " [" << int(impls.size()) << "]"
              << std::endl;
    all_units += int(impls.size());
    std::sort(impls.begin(), impls.end());
    for (auto &impl : impls) {
      std::cout << "   + " << impl << std::endl;
    }
  }
  std::cout << all_units << " units in all." << std::endl;
}

void export_misc(py::module &m) {
#if !defined(PYPY_VERSION) && PY_VERSION_HEX < 0x030C0000
  // PEP 509 versions cover replacement, insertion and deletion, including
  // direct mutations through vars(). They are available on CPython 3.10/11.
  m.def("_aot_namespace_versions", [](py::handle owner) -> py::object {
    auto *type = Py_TYPE(owner.ptr());
    if (type->tp_getattro != PyObject_GenericGetAttr || !type->tp_dictoffset)
      return py::none();
    auto dict = py::reinterpret_steal<py::object>(
        PyObject_GenericGetDict(owner.ptr(), nullptr));
    if (!dict)
      throw py::error_already_set();
    if (!PyDict_CheckExact(dict.ptr()))
      return py::none();
    auto version = [](PyObject *d) {
      return reinterpret_cast<PyDictObject *>(d)->ma_version_tag;
    };
    auto mro = py::reinterpret_borrow<py::tuple>(type->tp_mro);
    py::tuple versions(mro.size() + 1);
    versions[0] = py::int_(version(dict.ptr()));
    for (size_t i = 0; i < mro.size(); ++i) {
      auto *base = reinterpret_cast<PyTypeObject *>(mro[i].ptr());
      versions[i + 1] = py::int_(version(base->tp_dict));
    }
    return versions;
  });
#endif
#ifdef TI_WITH_VULKAN
  m.def("specialize_spirv_shader", [](py::bytes source,
                                      const std::unordered_map<uint32_t, std::string> &values) {
    const std::string bytes = source;
    if (bytes.size() % sizeof(uint32_t))
      throw std::invalid_argument("SPIR-V specialization requires complete words");
    std::vector<uint32_t> input(bytes.size() / sizeof(uint32_t));
    std::memcpy(input.data(), bytes.data(), bytes.size());
    std::vector<uint32_t> output;
    {
      py::gil_scoped_release release;
      output = lang::vulkan::specialize_spirv_shader(input, values);
    }
    return py::bytes(reinterpret_cast<const char *>(output.data()), output.size() * sizeof(uint32_t));
  });
#endif
#if defined(TI_WITH_CUDA)
  m.def("probe_cuda_external_library", &probe_cuda_external_library,
        py::arg("provider_id"), py::arg("library_path") = "");
  m.def("cuda_external_library_status", &cuda_external_library_status);
#else
  m.def("probe_cuda_external_library", [](const std::string &provider_id,
                                           const std::string &) {
    if (provider_id != "cublas" && provider_id != "cusparse" &&
        provider_id != "cufft") {
      throw std::invalid_argument("unsupported CUDA external provider: " +
                                  provider_id);
    }
    py::dict native_facts;
    native_facts["probe_policy"] = "explicit_transient_load";
    native_facts["provider_enablement_changed"] = false;
    native_facts["provider_selection_changed"] = false;
    py::dict result;
    result["provider_id"] = provider_id;
    result["external_component_probed"] = false;
    result["discovery"] = "missing";
    result["unavailable_reason"] = "cuda_backend_not_compiled";
    result["provider_abi"] = py::none();
    result["provider_version"] = py::none();
    result["last_error"] = py::none();
    result["failure_scope"] = py::none();
    result["native_facts"] = std::move(native_facts);
    return result;
  }, py::arg("provider_id"), py::arg("library_path") = "");
  m.def("cuda_external_library_status", [](const std::string &provider_id) {
    if (provider_id != "cublas" && provider_id != "cusparse" &&
        provider_id != "cufft") {
      throw std::invalid_argument("unsupported CUDA external provider: " +
                                  provider_id);
    }
    py::dict native_facts;
    native_facts["status_policy"] = "passive_existing_loader";
    native_facts["external_component_probed"] = false;
    native_facts["provider_enablement_changed"] = false;
    native_facts["provider_selection_changed"] = false;
    py::dict result;
    result["provider_id"] = provider_id;
    result["library_loaded"] = false;
    result["provider_abi"] = py::none();
    result["provider_version"] = py::none();
    result["native_facts"] = std::move(native_facts);
    return result;
  });
#endif
  py::class_<Config>(m, "Config");  // NOLINT(bugprone-unused-raii)
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p)
        std::rethrow_exception(p);
    } catch (const ExceptionForPython &e) {
      PyErr_SetString(PyExc_RuntimeError, e.what());
    }
  });

  py::class_<Task, std::shared_ptr<Task>>(m, "Task")
      .def("initialize", &Task::initialize)
      .def("run",
           static_cast<std::string (Task::*)(const std::vector<std::string> &)>(
               &Task::run));

  py::class_<Benchmark, std::shared_ptr<Benchmark>>(m, "Benchmark")
      .def("run", &Benchmark::run)
      .def("test", &Benchmark::test)
      .def("initialize", &Benchmark::initialize);

#define TI_EXPORT_LOGGING(X)               \
  m.def(#X, [](const std::string &msg) {   \
    taichi::Logger::get_instance().X(msg); \
  });

  m.def("flush_log", []() { taichi::Logger::get_instance().flush(); });

  TI_EXPORT_LOGGING(trace);
  TI_EXPORT_LOGGING(debug);
  TI_EXPORT_LOGGING(info);
  TI_EXPORT_LOGGING(warn);
  TI_EXPORT_LOGGING(error);
  TI_EXPORT_LOGGING(critical);

  m.def("print_all_units", print_all_units);
  m.def("set_core_state_python_imported", CoreState::set_python_imported);
  m.def("set_logging_level", [](const std::string &level) {
    Logger::get_instance().set_level(level);
  });
  m.def("logging_effective", [](const std::string &level) {
    return Logger::get_instance().is_level_effective(level);
  });
  m.def("set_logging_level_default",
        []() { Logger::get_instance().set_level_default(); });
  m.def("set_core_trigger_gdb_when_crash",
        CoreState::set_trigger_gdb_when_crash);
  m.def("test_raise_error", test_raise_error);
  m.def("get_default_float_size", []() { return sizeof(real); });
  m.def("trigger_sig_fpe", []() {
    int a = 2;
    a -= 2;
    return 1 / a;
  });
  m.def("print_profile_info",
        [&]() { Profiling::get_instance().print_profile_info(); });
  m.def("clear_profile_info",
        [&]() { Profiling::get_instance().clear_profile_info(); });
  m.def("export_compile_profile_csv", [](const std::string &path) {
    return Profiling::get_instance().export_csv(path);
  });
  m.def("export_compile_profile_trace", [](const std::string &path) {
    return Profiling::get_instance().export_chrome_trace(path);
  });
  // P-Compile-7: runtime toggle for ti.compile_profile() context manager.
  m.def("set_compile_profile_runtime_enabled",
        &Profiling::set_tracing_runtime_override);
  m.def("clear_compile_profile_runtime_override",
        &Profiling::clear_tracing_runtime_override);
  m.def("is_compile_profile_enabled", &Profiling::is_tracing_enabled);

  // R1.c: read-only memory pool diagnostic snapshots. Adds one extra mutex
  // acquire per call; not on any hot path. See compile_doc/运行时优化规划.md
  // §3.1 for the exposed-fields contract.
  m.def("get_host_memory_pool_stats", [](taichi::lang::Program *program) {
    auto s = program ? program->get_host_memory_pool_stats()
                     : taichi::lang::HostMemoryPool::get_instance().get_stats();
    py::dict d;
    d["allocate_count"] = s.allocate_count;
    d["release_count"] = s.release_count;
    d["bytes_allocated_total"] = s.bytes_allocated_total;
    d["bytes_released_total"] = s.bytes_released_total;
    d["raw_chunks"] = s.raw_chunks;
    d["raw_bytes"] = s.raw_bytes;
    d["unified_chunks"] = s.unified_chunks;
    d["requested_live_bytes"] = s.requested_live_bytes;
    d["reserved_bytes"] = s.reserved_bytes;
    d["committed_bytes"] =
        s.committed_bytes_available ? py::cast(s.committed_bytes) : py::none();
    d["capacity_bytes"] = s.capacity_bytes;
    d["used_bytes"] = s.used_bytes;
    d["available_bytes"] = s.available_bytes;
    d["alignment_waste_bytes"] = s.alignment_waste_bytes;
    d["unreclaimed_released_bytes"] = s.unreclaimed_released_bytes;
    d["wasted_bytes"] = s.wasted_bytes;
    d["slab_chunks"] = s.slab_chunks;
    d["large_chunks"] = s.large_chunks;
    d["exclusive_chunks"] = s.exclusive_chunks;
    d["peak_requested_live_bytes"] = s.peak_requested_live_bytes;
    d["peak_reserved_bytes"] = s.peak_reserved_bytes;
    d["peak_used_bytes"] = s.peak_used_bytes;
    d["peak_wasted_bytes"] = s.peak_wasted_bytes;
    d["peak_chunks"] = s.peak_chunks;
    return d;
  }, py::arg("program") = nullptr);
  m.def("get_device_memory_pool_stats", []() {
    auto s = taichi::lang::DeviceMemoryPool::get_instance().get_stats();
    py::dict d;
    d["allocate_count"] = s.allocate_count;
    d["release_count"] = s.release_count;
    d["bytes_allocated_total"] = s.bytes_allocated_total;
    d["bytes_released_total"] = s.bytes_released_total;
    d["cache_hit_count"] = s.cache_hit_count;
    d["cache_miss_count"] = s.cache_miss_count;
    d["raw_chunks"] = s.raw_chunks;
    d["raw_bytes"] = s.raw_bytes;
    d["cached_blocks"] = s.cached_blocks;
    d["cached_bytes"] = s.cached_bytes;
    return d;
  });
  m.def("start_memory_monitoring", start_memory_monitoring);
  m.def("get_repo_dir", get_repo_dir);
  m.def("get_python_package_dir", get_python_package_dir);
  m.def("set_python_package_dir", set_python_package_dir);
  m.def("cuda_version", get_cuda_version_string);
  m.def("cuda_driver_api_version", []() -> py::object {
#if defined(TI_WITH_CUDA)
    auto &driver = taichi::lang::CUDADriver::get_instance_without_context();
    if (!driver.detected()) {
      return py::none();
    }
    return py::int_(driver.get_version_major() * 1000 +
                    driver.get_version_minor() * 10);
#else
    return py::none();
#endif
  });
  m.def("cuda_driver_provider", []() -> py::object {
#if defined(TI_WITH_CUDA)
    auto &driver = taichi::lang::CUDADriver::get_instance_without_context();
    if (!driver.detected()) {
      return py::none();
    }
    return py::str(
        taichi::lang::cuda::detail::driver_provider_name(driver.get_provider()));
#else
    return py::none();
#endif
  });
  m.def("cuda_conditional_graph_capabilities", []() {
    py::dict result;
#if defined(TI_WITH_CUDA)
    auto &driver = taichi::lang::CUDADriver::get_instance_without_context();
    const bool driver_loaded = driver.detected();
    const int driver_api_version = driver_loaded
                                       ? driver.get_version_major() * 1000 +
                                             driver.get_version_minor() * 10
                                       : 0;
    result["driver_loaded"] = driver_loaded;
    result["driver_api_version"] =
        driver_loaded ? py::cast(driver_api_version) : py::none();
    result["minimum_driver_api_version"] = 12080;
    result["driver_version_eligible"] =
        driver_loaded && driver_api_version >= 12080;
    const bool symbols_loaded =
        driver_loaded && driver.stream_begin_capture_to_graph.available() &&
        driver.stream_end_capture.available() &&
        driver.graph_create.available() &&
        driver.graph_conditional_handle_create.available() &&
        driver.graph_add_node.available() &&
        driver.graph_get_nodes.available() &&
        driver.graph_instantiate_with_flags.available() &&
        driver.graph_launch.available() && driver.graph_destroy.available() &&
        driver.graph_exec_destroy.available();
    const bool setter_compiled =
        taichi::lang::cuda::driver_cg_conditional_setter_compiled();
    const bool graph_setter_compiled =
        taichi::lang::cuda::driver_graph_conditional_setter_compiled();
    const bool ordinary_graph_symbols_loaded =
        driver_loaded && driver.stream_begin_capture.available() &&
        driver.stream_end_capture.available() &&
        driver.graph_instantiate_with_flags.available() &&
        driver.graph_launch.available() && driver.graph_destroy.available() &&
        driver.graph_exec_destroy.available();
    const bool masked_latch_compiled =
        taichi::lang::cuda::driver_graph_mask_latch_compiled();
    auto &cublas = taichi::lang::CUBLASDriver::get_instance();
    bool cublas_loaded = false;
    std::string cublas_failure;
    if (driver_loaded) {
      try {
        cublas_loaded = cublas.is_loaded() || cublas.load_cublas();
        if (!cublas_loaded)
          cublas_failure = "cuBLAS library could not be opened";
        else if (!cublas.cubSetWorkspace.available())
          cublas_failure = "cuBLAS does not export cublasSetWorkspace";
      } catch (const std::exception &error) {
        cublas_failure = error.what();
      } catch (const std::string &error) {
        cublas_failure = error;
      }
      if (!cublas_failure.empty()) {
        const char *path = std::getenv("TI_CUBLAS_LIBRARY_PATH");
        if (path && *path)
          cublas_failure = fmt::format("{}: {}", path, cublas_failure);
        else if (cublas_loaded)
          cublas_failure = fmt::format("{}: {}", cublas.loaded_library_name(), cublas_failure);
      }
    } else {
      cublas_failure = "CUDA driver is unavailable";
    }
    result["cublas_workspace_unavailable_reason"] = cublas_failure;
    const bool cublas_workspace_symbol_loaded =
        cublas_loaded && cublas.cubSetWorkspace.available();
    result["conditional_graph_symbols_loaded"] = symbols_loaded;
    result["device_setter_lowering_compiled"] = setter_compiled;
    result["general_device_setter_lowering_compiled"] = graph_setter_compiled;
    result["while_device_reset_compiled"] = graph_setter_compiled;
    result["ordinary_graph_symbols_loaded"] = ordinary_graph_symbols_loaded;
    result["internal_masked_latch_compiled"] = masked_latch_compiled;
    result["runtime_path_compiled"] = true;
    result["cublas_workspace_symbol_loaded"] = cublas_workspace_symbol_loaded;
    const bool base_available =
        driver_loaded && driver_api_version >= 12080 && symbols_loaded;
    result["stored_solver_device_control_available"] =
        base_available && setter_compiled && cublas_workspace_symbol_loaded;
    const bool exact_graph_control_available =
        base_available && graph_setter_compiled;
    const bool internal_masked_graph_available =
        ordinary_graph_symbols_loaded && masked_latch_compiled;
    const char *exact_control_unavailable_reason =
        !driver_loaded
            ? "cuda_driver_not_loaded"
            : (driver_api_version < 12080
                   ? "cuda_driver_api_below_12080"
                   : (!symbols_loaded
                          ? "cuda_conditional_graph_symbols_not_loaded"
                          : (!graph_setter_compiled
                                 ? "cuda_exact_control_lowering_not_compiled"
                                 : "none")));
    const char *masked_control_unavailable_reason =
        !driver_loaded
            ? "cuda_driver_not_loaded"
            : (!ordinary_graph_symbols_loaded
                   ? "cuda_graph_capture_symbols_not_loaded"
                   : (!masked_latch_compiled
                          ? "cuda_masked_control_lowering_not_compiled"
                          : "none"));
    result["general_graph_exact_control_available"] =
        exact_graph_control_available;
    result["nested_conditional_graph_available"] =
        exact_graph_control_available && driver.stream_get_capture_info_v2.available();
    result["nested_explicit_route_compiled"] = true;
    result["internal_masked_graph_available"] = internal_masked_graph_available;
    result["exact_control_unavailable_reason"] =
        exact_control_unavailable_reason;
    result["masked_control_unavailable_reason"] =
        masked_control_unavailable_reason;
    result["selected_general_graph_control"] =
        exact_graph_control_available
            ? "cuda_conditional_graph"
            : (internal_masked_graph_available ? "cuda_masked_bounded_graph"
                                               : "none");
    result["selected_general_graph_control_unavailable_reason"] =
        (exact_graph_control_available || internal_masked_graph_available)
            ? "none"
            : (std::string(masked_control_unavailable_reason) != "none"
                   ? masked_control_unavailable_reason
                   : exact_control_unavailable_reason);
    result["general_graph_device_control_available"] =
        exact_graph_control_available || internal_masked_graph_available;
    // Kept as the stored-solver compatibility aggregate. Generic Graph
    // consumers must use general_graph_device_control_available instead.
    result["fully_available"] =
        result["stored_solver_device_control_available"];
#else
    result["driver_loaded"] = false;
    result["driver_api_version"] = py::none();
    result["minimum_driver_api_version"] = 12080;
    result["driver_version_eligible"] = false;
    result["conditional_graph_symbols_loaded"] = false;
    result["device_setter_lowering_compiled"] = false;
    result["general_device_setter_lowering_compiled"] = false;
    result["while_device_reset_compiled"] = false;
    result["ordinary_graph_symbols_loaded"] = false;
    result["internal_masked_latch_compiled"] = false;
    result["runtime_path_compiled"] = false;
    result["cublas_workspace_unavailable_reason"] =
        "CUDA support was not built";
    result["cublas_workspace_symbol_loaded"] = false;
    result["stored_solver_device_control_available"] = false;
    result["general_graph_device_control_available"] = false;
    result["general_graph_exact_control_available"] = false;
    result["internal_masked_graph_available"] = false;
    result["exact_control_unavailable_reason"] =
        "cuda_backend_not_compiled";
    result["masked_control_unavailable_reason"] =
        "cuda_backend_not_compiled";
    result["selected_general_graph_control"] = "none";
    result["selected_general_graph_control_unavailable_reason"] =
        "cuda_backend_not_compiled";
    result["fully_available"] = false;
#endif
    return result;
  });
  auto cuda_bounded_dispatch_capabilities = [](bool run_probe) {
    py::dict result;
#if defined(TI_WITH_CUDA)
    auto &driver = taichi::lang::CUDADriver::get_instance_without_context();
    const bool driver_loaded = driver.detected();
    const int driver_api_version = driver_loaded
                                       ? driver.get_version_major() * 1000 +
                                             driver.get_version_minor() * 10
                                       : 0;
    const bool driver_version_eligible =
        driver_loaded && driver_api_version >= 12040;
    const bool required_symbols_loaded =
        driver_loaded && driver.launch_kernel_ex.available() &&
        driver.graph_upload.available() &&
        driver.stream_begin_capture.available() &&
        driver.stream_end_capture.available() &&
        driver.graph_instantiate_with_flags.available() &&
        driver.graph_launch.available() && driver.graph_destroy.available() &&
        driver.graph_exec_destroy.available();
    const bool update_compiled =
        taichi::lang::cuda::driver_graph_bounded_update_compiled();
    const auto probe =
        taichi::lang::cuda::driver_graph_bounded_probe(run_probe);
    const bool runtime_path_compiled = true;
    const bool exact_device_grid_available =
        driver_version_eligible && required_symbols_loaded && update_compiled &&
        probe.passed;
    result["driver_loaded"] = driver_loaded;
    result["driver_api_version"] =
        driver_loaded ? py::cast(driver_api_version) : py::none();
    result["minimum_driver_api_version"] = 12040;
    result["driver_version_eligible"] = driver_version_eligible;
    result["launch_kernel_ex_loaded"] =
        driver_loaded && driver.launch_kernel_ex.available();
    result["graph_upload_loaded"] =
        driver_loaded && driver.graph_upload.available();
    result["required_symbols_loaded"] = required_symbols_loaded;
    result["device_update_ptx_compiled"] = update_compiled;
    result["device_update_ptx_linked"] = probe.ptx_linked;
    result["setup_probe_attempted"] = probe.attempted;
    result["setup_probe_passed"] = probe.passed;
    result["zero_count_command_skip_qualified"] = probe.zero_count_skipped;
    result["launch_update_persists"] = probe.launch_update_persists;
    result["external_update_persists"] = probe.external_update_persists;
    result["partial_failure_capacity_safe"] =
        probe.partial_failure_capacity_safe;
    result["runtime_path_compiled"] = runtime_path_compiled;
    result["exact_device_grid_available"] = exact_device_grid_available;
    result["nested_parent_gated_updaters_compiled"] = update_compiled;
    result["probe_driver_error"] = probe.driver_error;
    result["probe_sparse_visited"] = probe.sparse_visited;
    result["probe_zero_visited"] = probe.zero_visited;
    result["probe_rebound_visited"] = probe.rebound_visited;
    result["probe_baseline_visited"] = probe.baseline_visited;
    result["probe_persistent_sparse_visited"] =
        probe.persistent_sparse_visited;
    result["probe_persistent_disabled_visited"] =
        probe.persistent_disabled_visited;
    result["probe_external_update_visited"] =
        probe.external_update_visited;
    result["probe_external_reset_visited"] = probe.external_reset_visited;
    result["probe_partial_failure_visited"] =
        probe.partial_failure_visited;
    result["probe_transient_retries"] = probe.transient_retries;
    result["probe_reason"] = probe.reason;
    std::string unavailable_reason = "none";
    if (!driver_loaded) {
      unavailable_reason = "cuda_driver_not_loaded";
    } else if (!driver_version_eligible) {
      unavailable_reason = "cuda_driver_api_below_12040";
    } else if (!required_symbols_loaded) {
      unavailable_reason = "cuda_device_update_symbols_unavailable";
    } else if (!update_compiled) {
      unavailable_reason = "cuda_device_update_lowering_not_compiled";
    } else if (!probe.passed) {
      unavailable_reason =
          probe.attempted ? probe.reason : "cuda_device_update_probe_not_run";
    }
    result["unavailable_reason"] = unavailable_reason;
#else
    (void)run_probe;
    result["driver_loaded"] = false;
    result["driver_api_version"] = py::none();
    result["minimum_driver_api_version"] = 12040;
    result["driver_version_eligible"] = false;
    result["launch_kernel_ex_loaded"] = false;
    result["graph_upload_loaded"] = false;
    result["required_symbols_loaded"] = false;
    result["device_update_ptx_compiled"] = false;
    result["device_update_ptx_linked"] = false;
    result["setup_probe_attempted"] = false;
    result["setup_probe_passed"] = false;
    result["zero_count_command_skip_qualified"] = false;
    result["launch_update_persists"] = false;
    result["external_update_persists"] = false;
    result["partial_failure_capacity_safe"] = false;
    result["runtime_path_compiled"] = false;
    result["exact_device_grid_available"] = false;
    result["nested_parent_gated_updaters_compiled"] = false;
    result["probe_driver_error"] = 0;
    result["probe_sparse_visited"] = 0;
    result["probe_zero_visited"] = 0;
    result["probe_rebound_visited"] = 0;
    result["probe_baseline_visited"] = 0;
    result["probe_persistent_sparse_visited"] = 0;
    result["probe_persistent_disabled_visited"] = 0;
    result["probe_external_update_visited"] = 0;
    result["probe_external_reset_visited"] = 0;
    result["probe_partial_failure_visited"] = 0;
    result["probe_transient_retries"] = 0;
    result["probe_reason"] = "cuda_backend_not_compiled";
    result["unavailable_reason"] = "cuda_backend_not_compiled";
#endif
    return result;
  };
  m.def("cuda_bounded_dispatch_capabilities",
        [cuda_bounded_dispatch_capabilities]() {
          return cuda_bounded_dispatch_capabilities(false);
        });
  m.def("cuda_bounded_dispatch_probe", [cuda_bounded_dispatch_capabilities]() {
    return cuda_bounded_dispatch_capabilities(true);
  });
  m.def("test_cpp_exception", [] {
    try {
      throw std::exception();
    } catch (const std::exception &e) {
      printf("caught.\n");
    }
    printf("test was successful.\n");
  });
  m.def("pop_python_print_buffer", []() { return py_cout.pop_content(); });
  m.def("toggle_python_print_buffer", [](bool opt) { py_cout.enabled = opt; });
  m.def("with_cuda", is_cuda_api_available);
  m.def("with_amdgpu", is_rocm_api_available);
#ifdef TI_WITH_METAL
  m.def("with_metal", taichi::lang::metal::is_metal_api_available);
#else
  m.def("with_metal", []() { return false; });
#endif
#ifdef TI_WITH_OPENGL
  m.def("with_opengl", taichi::lang::opengl::is_opengl_api_available,
        py::arg("use_gles") = false);
#else
  m.def("with_opengl", [](bool use_gles) { return false; });
#endif
#ifdef TI_WITH_VULKAN
  m.def("with_vulkan", taichi::lang::vulkan::is_vulkan_api_available);
  m.def("check_vulkan",
        [] { taichi::lang::vulkan::VulkanLoader::instance().init_checked(); });
  m.def("set_vulkan_visible_device",
        taichi::lang::vulkan::set_vulkan_visible_device);
#else
  m.def("with_vulkan", []() { return false; });
  m.def("check_vulkan",
        [] { throw std::runtime_error("Vulkan support was not built"); });
#endif
#ifdef TI_WITH_DX11
  m.def("with_dx11", taichi::lang::directx11::is_dx_api_available);
#else
  m.def("with_dx11", []() { return false; });
#endif
#ifdef TI_WITH_DX12
  m.def("with_dx12", taichi::lang::directx12::is_dx12_api_available);
#else
  m.def("with_dx12", []() { return false; });
#endif

  m.def("clean_offline_cache_files",
        lang::offline_cache::clean_offline_cache_files);

  py::class_<HackedSignalRegister>(m, "HackedSignalRegister").def(py::init<>());
}

}  // namespace taichi
