#pragma once

#include "taichi/python/lang/export_lang_bindings.h"

namespace taichi::lang_bindings {

// Record native primitive telemetry inside the existing pybind call. Keeping
// this at the binding boundary covers cold calls, cached plan descriptors and
// direct advanced usage without adding a second Python-to-C++ round trip.
template <typename Result, typename... Args>
auto tracked_native_program_method(Result (lang::Program::*method)(Args...)) {
  return [method](lang::Program *program, Args... args) -> Result {
    std::optional<lang::RuntimeTraceRecorder::Scope> trace;
    if (program->runtime_trace().enabled())
      trace.emplace(&program->runtime_trace(),
                    lang::RuntimeTraceEventKind::kNativeSubmission);
    try {
      if constexpr (std::is_void_v<Result>) {
        (program->*method)(std::forward<Args>(args)...);
        program->record_runtime_submission_stat(
            lang::RuntimeSubmissionKind::kNative, /*emit_instant=*/false);
      } else {
        Result result = (program->*method)(std::forward<Args>(args)...);
        program->record_runtime_submission_stat(
            lang::RuntimeSubmissionKind::kNative, /*emit_instant=*/false);
        return result;
      }
    } catch (...) {
      program->record_runtime_submission_failure();
      throw;
    }
  };
}

}  // namespace taichi::lang_bindings
