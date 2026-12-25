#pragma once

#include "taichi/util/lang_util.h"

#include "taichi/codegen/spirv/snode_struct_compiler.h"
#include "taichi/codegen/spirv/kernel_utils.h"
#include "taichi/codegen/spirv/spv_stats.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>

namespace taichi::lang {

class Kernel;

namespace spirv {

// Finalize a private task after optimization or incremental linking.
void finalize_aot_function_layout(std::vector<uint32_t> &words,
                                  spv_target_env env);

class KernelCodegen {
 public:
  struct Params {
    std::string ti_kernel_name;
    const Kernel *kernel{nullptr};
    const IRNode *ir_root{nullptr};
    std::vector<CompiledSNodeStructs> compiled_structs;
    Arch arch;
    DeviceCapabilityConfig caps;
    bool enable_spv_opt{true};  // kept for back-compat; ignored when spv_opt_level>0
    // 0 = no SPIR-V optimisation
    // 1 = fast (dead-code / dead-branch only)
    // 2 = standard (+ inlining, mem2reg-equivalent)
    // 3 = full  (all passes; legacy default behaviour)
    int spv_opt_level{3};
    // V2 (2026-04-26): when true and there are >= 2 offload tasks, run
    // per-task TaskCodegen + spvtools::Optimizer::Run on a fan-out of
    // worker threads. SPIR-V output is byte-identical to the serial path.
    bool parallel_codegen{false};
    bool omit_value_names{false};
    bool cas32_add_zero{false};
    bool preserve_float_roundtrips{false};
    uint32_t vulkan_stack_limit{0};
    // Cap on workers when parallel_codegen is true. Mirrors
    // CompileConfig::num_compile_threads. Single-task kernels always run
    // serially regardless of this value.
    int num_compile_threads{4};
    // V6 (2026-04-26): when true and spv_opt_level == 3, the level-3 pass
    // chain skips spvtools::CreateLoopUnrollPass(true). Saves a meaningful
    // fraction of compile time for loop-heavy kernels at the cost of
    // letting the GPU driver do the unrolling instead. Output SPIR-V will
    // differ from the unrolled version, so we extend the thread_local
    // OptCacheKey with this flag to keep cached Optimizer instances
    // separate.
    bool skip_loop_unroll{false};
    // B2 (2026-04-26): per-kernel SPIR-V optimizer pass disable list.
    // Sourced from CompileConfig::spirv_disabled_passes; the
    // thread_local Optimizer cache (OptCacheKey) keys on a stable hash
    // of this list so disabled-set toggles produce distinct cached
    // Optimizer instances. Empty list = full pass chain at the chosen
    // spv_opt_level (legacy behaviour, byte-identical SPIR-V).
    std::vector<std::string> disabled_passes;
    // G-6 (2026-05): task-level optimizer skip. When enabled, selected listgen
    // / clear-list / small SPIR-V tasks use optimizer level 0 while other tasks
    // keep spv_opt_level. This only changes SPIR-V output when the user
    // explicitly opts in.
    bool spirv_adaptive_opt{false};
    int spirv_adaptive_opt_threshold{64};
    // V8.b (2026-04-26): when true, the run() per-task fan-out checks
    // Program::in_compile_kernels_worker() and falls back to serial when
    // already inside an outer compile_kernels worker. Mirrors V7's LLVM
    // anti-double-pool behaviour. Symmetric with parallel_codegen so both
    // flags must be enabled to get the V2 inner pool, and the inner pool
    // is bypassed only when the outer pool is active.
    bool compile_dag_scheduler{false};
    // G11-A (2026-05): mirror of CompileConfig::bitmasked_clear_data_on_deactivate.
    // 当 true 时 TaskCodegen 在 SNodeOpType::deactivate(bitmasked) 路径上
    // 多发射一段「if (was_active) memset(cell, 0)」序列。改变 SPIR-V 输出，
    // 已通过 offline_cache_util.cpp 进入 cache key。
    bool bitmasked_clear_data_on_deactivate{false};
    // §16.12 (S2, 2026-05-05): mirror of
    // CompileConfig::spirv_listgen_subgroup_ballot. When true AND device
    // cap spirv_has_subgroup_ballot, generate_listgen_kernel emits
    // ballot-aggregated atomic. Output SPIR-V differs; serialized in
    // offline cache key.
    bool listgen_subgroup_ballot{false};
    // VS-3 (2026-05): mirror of CompileConfig::vulkan_listgen_reuse. This
    // does not change SPIR-V instructions, but emits TaskAttributes metadata
    // used by GfxRuntime to skip current listgen dispatches.
    bool vulkan_listgen_reuse{false};
    // VS-4 (2026-05): diagnostic-only SPIR-V optimizer stats. Does not change
    // emitted SPIR-V; only controls per-task logging in KernelCodegen::run().
    bool vulkan_spv_stats{false};
    std::string vulkan_spv_stats_filter{"sparse"};
    int vulkan_spv_stats_capacity{4096};
    bool vulkan_spv_stats_to_stderr{false};
    uint32_t compute_units{0};
    uint32_t subgroup_size{0};
  };

  explicit KernelCodegen(Params &&params);

  void run(TaichiKernelAttributes &kernel_attribs,
           std::vector<std::vector<uint32_t>> &generated_spirv);

  const std::vector<SpvStats> &last_run_stats() const {
    return last_run_stats_;
  }

 private:
  Params params_;
  KernelContextAttributes ctx_attribs_;
  // V2 (2026-04-26): no per-instance Optimizer pointer. Each task body
  // (whether on caller thread or a worker thread) fetches its own
  // thread_local Optimizer/SpirvTools via the file-scope helper in
  // spirv_codegen.cpp, keyed by (target_env, spv_opt_level). This keeps
  // the parallel path lock-free and respects spvtools' single-instance
  // thread-safety contract.
  spv_target_env target_env_{SPV_ENV_VULKAN_1_0};
  spvtools::OptimizerOptions spirv_opt_options_;
  std::vector<SpvStats> last_run_stats_;
};

}  // namespace spirv
}  // namespace taichi::lang
