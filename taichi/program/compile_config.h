#pragma once

#include <array>
#include "taichi/rhi/arch.h"
#include "taichi/util/lang_util.h"

namespace taichi::lang {

enum class CompileOption {
  compile_tier,
  advanced_optimization,
  llvm_opt_level,
  external_optimization_level,
  fast_math,
  full_simplify_global_iter_cap,
  count,
};

enum class CompileOptionSource : uint8_t {
  unspecified,
  frontend_default,
  environment,
  init_keyword,
  direct_assignment,
  derived,
  kernel_override,
  export_override,
};

inline constexpr std::array<const char *, static_cast<size_t>(CompileOption::count)>
    kCompileOptionNames{"compile_tier", "advanced_optimization", "llvm_opt_level",
                        "external_optimization_level", "fast_math",
                        "full_simplify_global_iter_cap"};

struct CompileConfig {
  Arch arch;
  bool debug;
  bool cfg_optimization;
  bool check_out_of_bound;
  // Frontend-only provenance bit. debug=True enables bounds checks only when
  // neither ti.init(check_out_of_bound=...) nor TI_CHECK_OUT_OF_BOUND
  // explicitly selected a value.
  bool check_out_of_bound_explicit{false};
  bool validate_autodiff;
  int simd_width;
  int opt_level;
  int external_optimization_level;
  // LLVM backend: 0=O0 (fast compile, worse runtime) … 3=O3 (default, best
  // runtime). Exposed so users can trade compile-time speed against kernel
  // performance on first cold launch. Does NOT affect SPIR-V opt (use
  // external_optimization_level for that). Included in the offline-cache key.
  int llvm_opt_level;
  // Internal AOT code contract, not an optimization tier or a JIT default.
  // Explicit tree-ID symbols survive serialization until resource binding.
  bool llvm_aot_relocatable_roots{false};
  // D2: compile-time optimization tier.
  // "fast"     - lowers backend optimizer level for faster cold compile
  //              (LLVM O0/O1 floor by backend; SPIR-V optimizer level 0).
  // "balanced" - default: keep current tiered full_simplify with one global
  //              pass batch per full_simplify call.
  // "full"     - when the global-pass cap is still at the default balanced
  //              value, normalize it to 0 before cache lookup so LICM / CSE /
  //              CFG can re-run to fixed point under the tiered scheduler.
  // Included in the offline-cache key; per-kernel @ti.kernel(opt_level=...)
  // overrides this field before IR/codegen/cache lookup.
  std::string compile_tier{"balanced"};
  // V2 (2026-04-26): when true, the SPIR-V backend's KernelCodegen::run
  // dispatches per-task TaskCodegen + spvtools::Optimizer::Run on parallel
  // worker threads (cap = num_compile_threads). Each worker fetches its own
  // thread_local Optimizer cache (V3), so spvtools' single-instance
  // thread-safety constraints are not violated. Default false to keep
  // legacy serial behaviour for all existing users; opt-in via
  // ti.init(spirv_parallel_codegen=True). Not part of the offline-cache
  // key (per-task SPIR-V output must be byte-identical between OFF and ON).
  // Vulkan AOT modules borrowing this Program also use the worker limit to
  // specialize independent large tasks during prepare.
  bool spirv_parallel_codegen{false};
  // V6 (2026-04-26): when true and spv_opt_level == 3, the SPIR-V backend
  // skips spvtools' CreateLoopUnrollPass(true) — the single most expensive
  // optimizer pass in the level-3 chain. Modern Vulkan drivers (NV / AMD /
  // Intel / Mesa) all unroll loops in their own shader compilers, so the
  // spvtools-side unroll is largely redundant and only inflates compile
  // time. Default false to preserve legacy SPIR-V output bit-exactly;
  // opt-in via ti.init(spirv_skip_loop_unroll=True). Unlike the scheduling-
  // only spirv_parallel_codegen switch, this changes emitted SPIR-V and is
  // therefore part of the offline-cache key.
  bool spirv_skip_loop_unroll{false};
  // Phase 1c-D (taichi-forge 0.3.x): opt-in for the experimental sparse SNode
  // path on the Vulkan backend (bitmasked storage + listgen for depth-1
  // single/multi-axis bitmasked). Default false matches the vanilla taichi
  // 1.7.4 behaviour of refusing sparse on Vulkan. When true, Program ctor
  // calls set_vulkan_sparse_experimental(true) which makes
  // is_extension_supported(Arch::vulkan, Extension::sparse) return true; the
  // legacy env var TI_VULKAN_SPARSE=1 is still honoured for backwards
  // compatibility (see extension.cpp). Not part of the offline-cache key:
  // the resulting SPIR-V differs structurally only when the user actually
  // declares sparse SNodes, which already segregates the cache by SNode tree
  // hash.
  // §13 (2026-05-02): default flipped from false -> true after the full P4
  // matrix (g10_full_ndrange_pointer_3d / g10_inactive_read_zero /
  // vulkan_pointer_smoke / listgen / ported / deactivate_all / recycle /
  // race / c2_4b_demo_workload, 9 scripts) was verified PASS on the current
  // pyd. A one-shot TI_WARN at Program ctor advertises the experimental
  // status whenever the path is actually exercised on Arch::vulkan. Users
  // can opt out via ti.init(vulkan_sparse_experimental=False) which fully
  // restores the vanilla 1.7.4 "reject sparse on Vulkan" behaviour, including
  // after ti.reset(), unless the legacy TI_VULKAN_SPARSE=1 force-enable path
  // is present.
  bool vulkan_sparse_experimental{true};
  // G9.1 (taichi-forge 0.3.0): opt-in for the experimental quant_array /
  // bit_struct path on the Vulkan backend. Default false matches vanilla
  // taichi 1.7.4 (quant_array is LLVM-only). When true, Program ctor calls
  // set_vulkan_quant_experimental(true) which makes
  // is_extension_supported(Arch::vulkan, Extension::quant) and
  // is_extension_supported(Arch::vulkan, Extension::quant_basic) return
  // true; the env var TI_VULKAN_QUANT=1 is honoured as a fallback. Codegen
  // is delivered incrementally: unimplemented sites (atomic add on
  // bit_struct, bit-pack/unpack on SPIR-V, etc.) raise TI_NOT_IMPLEMENTED
  // rather than silently miscompiling. Not part of the offline-cache key:
  // the resulting SPIR-V only differs when the user actually declares
  // bit_struct fields, which already segregates the cache by SNode tree
  // hash. Production quant_array workloads should remain on cpu / cuda
  // until the Vulkan codegen completes.
  bool vulkan_quant_experimental{false};
  // HSN-1/HSN-default (2026-05): default-on gate for the revived hash SNode
  // path. CPU/CUDA/Vulkan use a static open-addressing table sized before JIT
  // by the frontend-provided capacity/expected_active hint. Users can still
  // pass ti.init(hash_snode_experimental=False) to disable the public
  // SNode.hash() API while investigating regressions or reproducing vanilla
  // 1.7.4 disabled-hash behaviour. Not part of the offline-cache key: this
  // flag only allows building a hash SNode; the resulting tree, including the
  // exact capacity hint, is already in the SNode hash.
  bool hash_snode_experimental{true};
  // H4.1 (2026-05): default load factor used by hash SNode's frontend
  // capacity selector when the user passes max_active/expected_active but no
  // per-node hash_load_factor. This is intentionally resolved before SNodeTree
  // materialization so the backend still sees a fixed table capacity.
  double hash_snode_default_load_factor{0.5};
  // H4.6 (2026-05): opt-in active bucket list for hash SNode listgen. Default
  // OFF keeps the existing capacity scan and layout. When ON, backends may
  // use an active bucket list only while tombstone diagnostics prove the list
  // is not stale.
  bool hash_snode_active_list{false};
  // H4.7 (2026-05): opt-in hash SNode diagnostics counters. Default OFF
  // keeps the minimal table layout. H4.6 active-list implicitly needs the
  // tombstone counter for correctness fallback.
  bool hash_snode_diagnostics{false};
  // G7.4 (2026-05): opt-in compact child pool for `hash -> hash` / nested
  // hash. Default OFF keeps the inline child-container payload layout.
  // This changes generated SNode layout and must stay in the offline cache key.
  bool hash_snode_compact_child_pool{false};
  // B2 (2026-04-26): user-facing fine-grained SPIR-V optimizer pass
  // disable list. Each entry is a pass name (case-sensitive) matching one
  // of the spvtools::Create*Pass identifiers used in
  // spirv_codegen.cpp::get_thread_local_opt — without the "Create" prefix
  // and without the "Pass" suffix. Examples: "LoopUnroll",
  // "AggressiveDCE", "InlineExhaustive", "MergeReturn".
  // Default empty = full pass chain at the chosen spv_opt_level (legacy
  // behaviour, byte-identical SPIR-V output). Disabled passes are skipped
  // at Optimizer registration, so they cost neither register nor Run()
  // time. Different lists produce different SPIR-V bytes and so are
  // segregated in the offline cache (added to the cache key in
  // taichi/analysis/offline_cache_util.cpp).
  std::vector<std::string> spirv_disabled_passes;
  // G-6 (2026-05): opt-in task-level SPIR-V optimizer quick chain. When true,
  // listgen / clear-list / very small SPIR-V tasks skip spvtools Optimizer::Run
  // (effective optimizer level 0) instead of using the global level-3 chain.
  // Default false keeps emitted SPIR-V byte-identical to the
  // current global pass chain. Threshold is measured in pre-optimization
  // SPIR-V words; <=0 disables size-based quick mode but still quickens
  // listgen / clear-list tasks. Affects emitted SPIR-V and is part of the
  // offline cache key.
  bool spirv_adaptive_opt{false};
  // Resolved by the Vulkan producer. Semantic resource and dispatch names
  // are emitted independently of IR temporary value names.
  bool spirv_omit_value_names{false};
  // Opt-in lowering for read/write uint32 storage-buffer CAS loops.
  bool vulkan_cas32_add_zero{false};
  int spirv_adaptive_opt_threshold{64};
  // V7 (2026-04-26): anti double-pool oversubscription in the batched
  // Program::compile_kernels path. The outer ParallelExecutor already
  // saturates `num_compile_threads` worker threads with kernel-level tasks;
  // the inner LLVM compilation_workers pool would then fan out each
  // kernel's offloads on top of that, producing N*M concurrent threads on
  // a machine with far fewer CPU cores. P5_并行编译.md §4 measured this as
  // a 0.89x CPU regression. When true, while a thread is acting as an
  // outer compile_kernels worker, KernelCodeGen::compile_kernel_to_module
  // bypasses the inner pool and processes offloads serially inline (same
  // path as the single-offload bypass). Default true after V8.e validated
  // the LLVMContext type-pollution fix (tests/p4/v8d_validate.py: 20/20
  // stress reps incl. scalar N=16 T=8, sincos N=8 T=8, multi-offload N=16
  // T=8). Opt-out via ti.init(compile_dag_scheduler=False). Not part of
  // the offline-cache key (pure scheduling toggle — emitted bytecode is
  // byte-identical between OFF and ON).
  bool compile_dag_scheduler{true};
  // B-2.b (2026-05): runtime gating for the four pointer-SNode allocator
  // strategy macros that B-1 / B-2.a baked into the contract POD. Default
  // values mirror the legacy CMake-ON state so behaviour is byte-equivalent
  // when the user does not set the kwargs. Opt-out toggles let the user
  // recover vanilla 1.7.4 / earlier-fork behaviour without rebuilding.
  //   - vulkan_pointer_freelist: G1.b 自由链表回收（true=ON，layout 预留 head/links）
  //   - vulkan_pointer_ambient_zone: G10-P2 inactive read 路由零页（true=ON）
  //   - vulkan_pointer_cas_marker: G1.a CAS-marker-first alloc 协议（true=ON）
  //   - vulkan_pointer_pool_fraction: 池容量收缩比例 (0,1]，1.0=不收缩
  // 各字段语义详见 compile_doc/SNode_Vulkan_规划.md §10.4.3。
  bool vulkan_pointer_freelist{true};
  bool vulkan_pointer_ambient_zone{true};
  bool vulkan_pointer_cas_marker{true};
  // C-1.b (2026-05)：默认值由 1.0 改为 -1.0 哨兵（"未设置"）。
  // 仅当 (0, 1) 严格开区间内显式赋值时启用 fraction 缩放；其它
  // (含 -1.0 默认 / 1.0 / 越界值) 一律走 worst-case，与 LLVM 后端
  // "按需分配，不预先估算" 的语义对齐。fraction 仅作为 *显式* 全局
  // 缩放工具存在；per-SNode 精确容量请用 vk_max_active。
  double vulkan_pointer_pool_fraction{-1.0};
  // B-3.b (2026-05): 当 SNodeTree 内恰好 1 个 pointer SNode 时，把该 pointer 的
  // pool 元数据切到独立 NodeAllocatorPool descriptor binding（B-3.b 仅做 plumbing：
  // 申请独立 DeviceAllocation + 注册 input_buffer，codegen 仍读 root_buffer 子区
  // 间，行为字节等价）。多 pointer / 嵌套 pointer 自动回退 root。
  // §13 (2026-05-02): default ON. Earlier flip-then-revert in this same
  // session blamed c2_4b_demo_workload.py's chunked-path failure on
  // independent_pool=true; root cause was actually that
  // gfx_program.cpp built `PointerLayoutPolicy` straight from this flag,
  // so chunked+max_chunks>1 would land at indep_pool=false and emit
  // BufferInfo(Root,...) (kStorageBuffer) for cells that had a recorded
  // ptr_to_chunk_idx_ entry, tripping the kChunkedArrayPtr assert in
  // spirv_codegen.cpp::at_buffer. Fix lives in gfx_program.cpp
  // (coerce_pointer_policy_for_chunked) and re-enables this default.
  bool vulkan_pointer_independent_pool{true};
  // C-2.1 (2026-05): pointer SNode device-side allocator 选择。append-only
  // 骨架：合法值 {"bump", "chunked"}。默认 "bump" = 路线 B 行为，byte-equivalent。
  // "chunked" 在 C-2.2 之前**不可用**，C-2.1 仅做 plumbing（CompileConfig →
  //  Python kwarg → PointerLayoutPolicy → SpirvAllocatorContract → BumpOnly
  //  Params → cache key），factory 端遇到 "chunked" 抛 TI_NOT_IMPLEMENTED，
  //  绝不 silent 降级回 bump（与 C-1.b 删除 OOC 静默 fallback 同一原则）。
  // 详见 compile_doc/SNode_Vulkan_规划.md §12.2.0 / §12.2.1。
  std::string vulkan_pointer_allocator_kind{"bump"};
  // C-2.4.a (2026-05): chunked allocator 允许的最大 chunk 数。默认 1
  // 与 C-2.3 完全等价（单 chunk = 整池）。C-2.4.a 仅将该字段 plumbing
  // 到 contract.max_chunks，后续 step ii–v 才会在 SPIR-V 侧发射
  // descriptor array of buffers 以跨 chunk 寻址。该字段进入 offline cache
  // key，避免同一 SNode 在 max_chunks 改变后复用旧缓存。
  uint32_t vulkan_pointer_max_chunks{1};
  // C-9 (2026-05): pointer SNode alloc 协议改为 deterministic slot mapping
  // （new_slot = idx_u32 + 1）。详见 compile_doc/SNode_Vulkan_规划.md §14。
  // 默认 ON：消除 G10-P1 触发的 spin-loop device-lost；layout 端自动 gating
  //   `capacity >= worst_capacity && allocator_kind == "bump"`，不满足时强制
  //   降级到 cas_marker 路径（与本节落地前字节等价）。设 false 也可整体降级。
  bool vulkan_pointer_deterministic_slot{true};
  // CS-2 (2026-05): CUDA pointer SNode deterministic-slot allocation.
  // When true, eligible pointer SNodes (num_cells_per_container ==
  // total_num_cells_from_root, i.e. single-instance) skip the device-side
  // NodeManager bump allocator and use `atomicCAS(slot, 0, pool_base + i *
  // element_size)` to activate. Requires the default auto-sized per-SNode
  // pool path (`cuda_sparse_per_snode_pool && cuda_sparse_pool_auto_size`,
  // with no explicit fraction/size override) because the address comes from
  // its dedicated pool region. CUDA device-memory-pool support is also
  // required and disables the flag during executor initialization if absent.
  // Gate is checked at codegen time; ineligible configurations and SNodes
  // silently fall back to the legacy
  // NodeManager::allocate path. Default true: CS matrix 2026-05-07 shows
  // consistent positive gain on pointer rebuild workloads while neutral on
  // topology-stable struct-for reuse cases.
  bool cuda_pointer_deterministic_slot{true};
  // CS-1 (2026-05): CUDA pointer fast deactivate/reset. When true AND
  // cuda_pointer_deterministic_slot is ON, eligible single-instance
  // deterministic-slot pointer SNodes skip the 3-stage GC kernel chain;
  // pure pointer deactivate_all kernels are lowered to a fixed-grid bulk
  // slot reset. Default false preserves vanilla 1.7.4 semantics.
  bool cuda_pointer_fast_reset{false};
  // CS-3 (2026-05): CUDA LLVM sparse element-list reuse. When true,
  // clear_list/listgen keep an epoch per element list and skip rebuilding
  // a list if no pointer/bitmasked/dynamic active-set mutation has happened
  // since the previous build. Default true after P-3/P-4: the 2026-05-07
  // matrix shows consistent mean/median wins on both topology-stable and
  // pointer-rebuild sparse workloads. Users can set false to recover legacy
  // listgen behavior if a workload is sensitive to launch-tail variance.
  bool cuda_listgen_reuse{true};
  // G-4 (2026-05): host-side adaptive downgrade for CUDA listgen reuse.
  // When true and cuda_listgen_reuse is enabled, the CUDA kernel launcher
  // tracks per-SNode listgen skip hit-rate over a small sliding window. If a
  // topology-changing workload almost never reuses a list, host-side listgen
  // launch elision is temporarily disabled for that SNode and re-enabled once
  // the hit-rate recovers. Default false preserves the current CS-3 behavior.
  // Runtime-only: emitted LLVM and offline cache keys are unchanged.
  bool cuda_listgen_reuse_adaptive{false};
  // G11-A (2026-05): bitmasked SNode 在 deactivate 时是否同时把 cell 的 data
  // slot 清零。默认 true != vanilla 1.7.4 / taichi-dev 行为（仅翻 mask 位，
  // 不动 data；下次 activate 看到的是上次写入的旧值）。设为 true 后，
  // deactivate 路径上**唯一翻 1→0 的线程**（atomic_and 旧值的 bit==1）会
  // 额外把 `node + element_size * i` 处的 element_size 字节 memset 0。
  // 这与 dense 的"零初始化"语义对齐，也对齐 OpenVDB / NanoVDB 的
  // setValueOff → background_value(0) 约定，使 `parent.deactivate_all()
  // → 重 activate → += dx` 这种典型 sparse 累加 workload 在 sparse 与
  // dense 上得到等价结果。
  // 只覆盖 bitmasked SNode；pointer SNode 的 LLVM 后端已通过 NodeManager
  // gc 的 memset 自动满足；SPIR-V pointer 的 deterministic-slot 语义不在
  // 本字段范围（详见 SNode_Vulkan_规划.md §15.4）。
  // 进入 cache key（offline_cache_util.cpp）。
  bool bitmasked_clear_data_on_deactivate{true};
  int max_vector_width;
  bool print_preprocessed_ir;
  bool print_ir;
  bool print_accessor_ir;
  bool print_ir_dbg_info;
  bool serial_schedule;
  bool simplify_before_lower_access;
  bool lower_access;
  bool simplify_after_lower_access;
  bool move_loop_invariant_outside_if;
  // 2026-04-27 (P-Compile-8 默认值审计): fork-added pass，vanilla 1.7.4 无此项。
  // 实测 cold compile +5-15%（SNode-heavy kernel），runtime 仅 1-3% 帮助且仅作用于
  // 反复读取同一全局指针的窄场景。物理仿真主路径不敏感，故默认翻 false 对齐 vanilla。
  // 用户仍可显式 ti.init(cache_loop_invariant_global_vars=True) 打开。
  bool cache_loop_invariant_global_vars{false};
  // 2026-04-27 (P9.D): full_simplify outer fixed-point 改用 local→global
  // 分级调度：先把 local pass（extract_constant / binary_op_simplify /
  // constant_fold / die / alg_simp / simplify）跑到本地不动点，再跑一次
  // 全部 global pass（LICM / whole_kernel_cse / cfg_optimization），如
  // global 改动了 IR 则回到 local 不动点继续。语义与既有 outer-loop
  // 等价（每次 global 看到的都是 local 不动点 IR，只多不少候选），但
  // 砍掉了 "local 还在小改 → 又跑一次大 global" 的浪费。
  // P2.b/P2.c 的 first_iteration 跳过 global 是错的；本调度始终至少跑
  // 一次 global 来检查是否还有候选，避免当年的语义退化。
  // 灰度阶段默认 false；profile 验证无回归后翻 true。
  bool tiered_full_simplify{true};
  // 2026-04-28 (P9.E): full_simplify outer-loop global-pass cap.
  // Limits how many times each `full_simplify` outer iteration is allowed
  // to run the three expensive global passes (loop_invariant_code_motion,
  // whole_kernel_cse, cfg_optimization). Once the cap is reached the
  // outer loop only continues when local passes are still mutating the
  // IR; further global runs are skipped.
  //   1 (default) — equivalent to the historical `first_iteration` guard
  //                 P2.b/P2.c had: globals run exactly once per
  //                 full_simplify call. The IR after this still goes
  //                 through downstream passes (lower_access, demote_*,
  //                 ...), each of which calls full_simplify again, so the
  //                 globals will eventually see new candidates produced
  //                 by those passes — they are just not re-run within a
  //                 single full_simplify call after their candidate set
  //                 is already drained on iter 1.
  //   0           — unlimited (re-revert to pre-P9.E behaviour: globals
  //                 run every outer iteration until fixed-point).
  //   N > 1       — explicit cap for diagnostic / safety net use.
  // Per [optimization-workflow.instructions.md] §1.1, the runtime-
  // performance / correctness baseline is vanilla 1.7.4 (≥95% step
  // time / numerically equivalent). Cap=1 produces IR that is at least
  // as well-optimized as vanilla 1.7.4's first-outer-iter output (vanilla
  // also runs CSE/LICM/CFG on iter 1; vanilla then keeps iterating, but
  // §2.5 of compile_doc/性能回归根因分析.md established that the marginal
  // optimization beyond iter 1 is ≪0.5% on physics workloads while the
  // compile-time cost is 30-80%).
  int full_simplify_global_iter_cap{1};
  // 2026-04-28 (P9.A-2 / F2): auto-promote @ti.func from Python-side AST
  // inline expansion to is_real_function=True (C++ FuncCallStmt + per-
  // signature IR cache) once expansion wall time exceeds threshold.
  // LLVM-only (FuncCallStmt visitor exists only in codegen_llvm.cpp).
  // Default OFF; preserves vanilla 1.7.4 semantics. Cache key includes
  // both fields so toggling invalidates offline cache cleanly.
  bool auto_real_function{false};
  // Cumulative inline-expansion wall time (microseconds) per @ti.func that
  // triggers promotion. 1 ms ~ "function is being repeatedly traced for
  // multi-millisecond cost" — see compile_doc/优化总规划.md §P9.A.
  int auto_real_function_threshold_us{1000};
  // 2026-04-28 (P9.A-3 / F3): IR-level reverse fallback for auto_real_function.
  // After F2 promotes a func to FuncCallStmt, the inliner can selectively
  // inline back small callees so that "small + frequent" funcs do not pay
  // a perma-call cost. budget = max statement count of a callee for which
  // inlining is allowed. 0 = disabled (no inline-back, FuncCallStmt
  // preserved). Default OFF — F3 is plumbed but quiescent until F1
  // telemetry confirms the real distribution warrants activation.
  int auto_real_function_inline_budget{0};
  bool demote_dense_struct_fors;
  // P-Sparse-Listgen-1 (forge 2026-05): on SPIR-V backends, only the FINAL
  // (clear+listgen) pair along the SNode path actually contributes to
  // listgen_buffer; every intermediate listgen overwrites the same buffer
  // and ClearListStmt is a no-op kernel on SPIR-V. When true and
  // arch_uses_spirv(arch), offload.cpp::emit_struct_for emits only the final
  // (clear+listgen) pair, skipping path_len-2 redundant dispatches per
  // sparse struct_for. LLVM (cpu/cuda) backends are unaffected because
  // their element_listgen_root/nonroot runtime helpers actually build per
  // level element lists. fit() force-enables on spirv archs.
  bool spirv_skip_intermediate_listgen;
  // §16.12 (S2, 2026-05-05): when true AND device cap
  // spirv_has_subgroup_ballot is supported, generate_listgen_kernel emits
  // a subgroup-ballot aggregated atomic instead of one OpAtomicIAdd per
  // active thread. Reduces atomic contention on listgen_buffer[0] from N
  // (active lanes) to 1 per subgroup. Default false (opt-in). Output
  // SPIR-V differs and is keyed into the offline cache hash.
  bool spirv_listgen_subgroup_ballot{false};
  // CUDA / AMDGPU listgen uses the declared parent-container count times
  // slices per container, capped by the hardware-saturating launch width.
  // This removes idle blocks without changing the runtime grid-stride loop
  // or limiting logical work. Root listgen instead
  // distributes output slices across threads. Hash uses a different mapping
  // and retains the saturating launch. CPU/SPIR-V ignore this flag; Vulkan
  // derives its dispatch size from its own scan capacity. Default true.
  bool listgen_static_grid_dim{true};
  // VS-1 (2026-05): Vulkan/GFX listgen scratch buffer sizing.
  // Default false preserves the legacy single 32 MiB allocation. When true
  // and vulkan_listgen_buffer_MB == 0, GfxRuntime grows the shared
  // [count, idx...] listgen buffer from the materialized SNodeTree/listgen
  // task upper bound instead of preallocating 32 MiB for small sparse trees.
  // This is runtime-only; emitted SPIR-V is unchanged.
  bool vulkan_listgen_dynamic_size{true};
  // Explicit Vulkan listgen buffer size in MiB. 0 means no override. When set,
  // this is a hard cap: launch-time capacity checks report an error instead
  // of silently writing past the [count, idx...] buffer.
  int vulkan_listgen_buffer_MB{0};
  // VS-2 (2026-05): opt-in Vulkan dispatch/barrier runtime cache. When true,
  // Vulkan reuses identical descriptor sets and GfxRuntime replaces per-dispatch
  // global memory barriers with deferred shader-buffer barriers. Runtime-only;
  // emitted SPIR-V and offline cache keys are unchanged.
  bool vulkan_dispatch_cache{false};
  // Descriptor-set cache size/LRU only take effect when vulkan_dispatch_cache
  // is true. LRU eviction drops cache references only; in-flight command
  // buffers keep descriptor sets alive through vkapi::DeviceObjVkCommandBuffer
  // refs, so no fence wait is required for descriptor-cache eviction itself.
  int vulkan_dispatch_cache_size{1024};
  bool vulkan_descriptor_cache_lru{true};
  // Deprecated no-op compatibility field. The standalone listgen-only barrier
  // subpath was redundant with vulkan_dispatch_cache; dispatch_cache still uses
  // the narrow count-slot barrier internally, while this field is ignored.
  bool vulkan_listgen_lite_barrier{false};
  // VS-3 (2026-05): Vulkan listgen host-side reuse. When true,
  // SPIR-V task metadata records sparse list SNode ids and topology mutation
  // hints, and GfxRuntime may skip a listgen dispatch if the shared listgen
  // buffer already holds a current list for that SNode. Runtime metadata-only;
  // included in the offline cache key so ON/OFF runs do not reuse stale task
  // attributes. Default true after the VS-1/VS-2/VS-3 matrix showed no
  // correctness, VRAM, mean/median/p95 regression for VS-3 alone.
  bool vulkan_listgen_reuse{true};
  // G-4 (2026-05): host-side adaptive downgrade for Vulkan listgen reuse.
  // When true and vulkan_listgen_reuse is enabled, GfxRuntime tracks per-SNode
  // listgen skip hit-rate and temporarily disables host-side listgen skipping
  // for topology-changing workloads that almost never hit the reuse path.
  // Default false preserves current VS-3 behavior. Runtime-only: SPIR-V output
  // and offline cache keys are unchanged.
  bool vulkan_listgen_reuse_adaptive{false};
  // VS-4 (2026-05): opt-in Vulkan SPIR-V optimizer diagnostics. When true,
  // KernelCodegen logs per-offload optimizer stats (task type, sparse/listgen
  // classification, optimizer run/ok, before/after SPIR-V words, skipped
  // passes). Diagnostic-only: does not change emitted SPIR-V and is not part
  // of the offline cache key. Default OFF to avoid log noise and compile-time
  // measurement perturbation.
  bool vulkan_spv_stats{false};
  std::string vulkan_spv_stats_filter{"sparse"};
  int vulkan_spv_stats_capacity{4096};
  bool vulkan_spv_stats_to_stderr{false};
  bool advanced_optimization;
  bool constant_folding;
  bool use_llvm;
  bool verbose_kernel_launches;
  bool kernel_profiler;
  bool timeline{false};
  bool verbose;
  bool fast_math;
  bool flatten_if;
  bool make_thread_local;
  bool make_block_local;
  bool detect_read_only;
  bool real_matrix_scalarize;
  bool force_scalarize_matrix;
  bool half2_vectorization;
  bool make_cpu_multithreading_loop;
  DataType default_fp;
  DataType default_ip;
  DataType default_up;
  std::string extra_flags;
  int default_cpu_block_dim;
  bool cpu_block_dim_adaptive;  // Legacy no-op; retained for configuration ABI.
  int default_gpu_block_dim;
  // Cold device facts used only to choose ordinary default launch geometry.
  // Zero units means unknown; these are tuning hints, never deployment minima.
  uint32_t gpu_compute_unit_count{0};
  uint32_t gpu_subgroup_size{32};
  int gpu_max_reg;
  int ad_stack_size{0};  // 0 = adaptive
  // The default size when the Taichi compiler is unable to automatically
  // determine the autodiff stack size.
  int default_ad_stack_size{32};

  int saturating_grid_dim;
  int max_block_dim;
  int cpu_max_num_threads;
  int random_seed;

  // LLVM backend options:
  bool print_struct_llvm_ir;
  bool print_kernel_llvm_ir;
  bool print_kernel_llvm_ir_optimized;
  bool print_kernel_asm;
  bool print_kernel_amdgcn;

  // CUDA/AMDGPU backend options:
  float64 device_memory_GB;
  float64 device_memory_fraction;
  // P-Sparse-Mem-1: when > 0, overrides the size of the lazy sparse-trigger
  // runtime memory pool on CUDA (the pool used by NodeAllocatorPool for
  // sparse SNode dynamic chunk allocation). Default 0 means "fall back to
  // device_memory_GB", preserving legacy behavior. Setting this lower than
  // device_memory_GB lets sparse programs that don't need 1 GB of dynamic
  // allocation avoid the up-front lazy preallocation; runtime activate()
  // beyond this size will fail in the same way it currently fails when
  // exceeding device_memory_GB.
  float64 cuda_sparse_pool_size_GB;

  // P-Sparse-Mem-3 (2026-05-05): floor (MiB) for the auto-sized sparse pool
  // when both `device_memory_fraction` and `cuda_sparse_pool_size_GB` are 0.
  // Each NodeAllocator chunk is ~16 MiB; the floor controls how many chunks
  // are pre-reserved for sparse activation when the SNode-derived heuristic
  // is small. 128 MiB (= 8 chunks) covers the validated mpm-shaped 64^3
  // workload (peak 5 chunks). Workloads with higher sparse activation peaks
  // can raise this knob or use `cuda_sparse_pool_size_GB` directly.
  int32_t cuda_sparse_pool_size_floor_MiB;

  // P-Sparse-Mem-2-A v2 (2026-05-05): when true (and `device_memory_fraction
  // == 0` and `cuda_sparse_pool_size_GB == 0`), derive the cuda sparse pool
  // size from the SNode tree by mirroring the device-side `NodeManager`
  // chunk geometry (3 ListManager + (1 + headroom) data chunks per gc-able
  // snode, plus baseline). `device_memory_GB` becomes a warn-only sanity
  // threshold, no longer a silent cap.
  //
  // Default `true` uses the SNode-wide active-cell bound, NodeManager chunk
  // geometry, list metadata, and bounded GC headroom. Explicit
  // `device_memory_fraction` / `cuda_sparse_pool_size_GB` still bypass this
  // path. `device_memory_GB` is a warning threshold for the derived size,
  // not a silent clamp that can recreate a device-side OOM.
  bool cuda_sparse_pool_auto_size{true};

  // Phase 1 (2026-05-06): carve per-SNode data regions from within the
  // single global pool buffer. When true (and cuda_sparse_pool_auto_size is
  // active), each gc-able SNode gets its own bump region for data chunks,
  // decoupling per-SNode allocation from the global metadata pool without
  // extra cuMemAlloc calls. Default true — Phase 1-D eliminates the VRAM
  // penalty that previously kept this off.
  bool cuda_sparse_per_snode_pool{true};

  // Opengl backend options:
  bool allow_nv_shader_extension{true};

  bool quant_opt_store_fusion{true};
  bool quant_opt_atomic_demotion{true};

  // Mesh related.
  // MeshTaichi options
  bool make_mesh_block_local{true};
  bool optimize_mesh_reordered_mapping{true};
  bool mesh_localize_to_end_mapping{true};
  bool mesh_localize_from_end_mapping{false};
  bool mesh_localize_all_attr_mappings{false};
  bool demote_no_access_mesh_fors{true};
  bool experimental_auto_mesh_local{false};
  int auto_mesh_local_default_occupacy{4};

  // Offline cache options
  bool offline_cache{false};
  std::string offline_cache_file_path{get_repo_dir() + "ticache"};
  std::string offline_cache_cleaning_policy{
      "lru"};  // "never"|"version"|"lru"|"fifo"
  int offline_cache_max_size_of_files{100 * 1024 *
                                      1024};   // bytes, default: 100MB
  double offline_cache_cleaning_factor{0.25};  // [0.f, 1.f]

  int num_compile_threads{4};
  std::string vk_api_version;

  // Deprecated no-op compatibility fields. The old standalone Vulkan launch
  // args/ret buffer pool had near-zero measured ROI and is superseded by the
  // fence-safe gfx_ctx_buffer_ring path used by dispatch_cache.
  bool vulkan_launch_buffer_pool{false};
  int vulkan_launch_buffer_pool_capacity{64};
  // G-1 (2026-05): GFX ctx args/ret buffer ring. Default OFF. ON keeps a
  // bounded number of in-flight ctx buffers per size/usage class and only
  // reuses them after a submit/wait boundary, avoiding in-flight descriptor
  // mutation while reducing handle churn for Vulkan descriptor cache tests.
  // If a size/usage class reaches gfx_ctx_buffer_ring_size, GfxRuntime flushes
  // and waits before taking a slot, preferring correctness/stability over a
  // risky overwrite. Larger values trade a small amount of VRAM for fewer waits.
  bool gfx_ctx_buffer_ring{false};
  int gfx_ctx_buffer_ring_size{8};
  // G-2 (2026-05): GFX command-list lazy submit. Default OFF preserves the
  // legacy timeout-based submit policy. When ON, GfxRuntime delays the 2 ms
  // timeout submit until the current command list has recorded at least
  // gfx_cmdlist_max_dispatches dispatches. This is a batching target rather
  // than a hard submit cap: sync/readback/explicit flush still submit
  // immediately, and reaching the target only re-enables the legacy timeout
  // check. Set <=0 to disable the batching target while keeping old timeout
  // semantics for diagnostics.
  bool gfx_cmdlist_lazy_submit{false};
  int gfx_cmdlist_max_dispatches{8};

  size_t cuda_stack_limit{0};
  // Estimated private bytes per invocation and recursive Vulkan component.
  // Zero selects the adaptive default. Positive values constrain SPIR-V
  // frame arrays at compile time, independently of the CUDA driver limit.
  uint32_t vulkan_stack_limit{0};

  // Diagnostic/selection provenance, deliberately excluded from code identity.
  // Python setters record assignments, including explicit False, 0 and 1.
  // Native callers can mark a value explicitly with set_option_source().
  std::array<CompileOptionSource, static_cast<size_t>(CompileOption::count)>
      option_sources{};

  CompileOptionSource option_source(CompileOption option) const {
    return option_sources[static_cast<size_t>(option)];
  }
  void set_option_source(CompileOption option, CompileOptionSource source) {
    option_sources[static_cast<size_t>(option)] = source;
  }

  CompileConfig();

  bool cuda_pointer_deterministic_pool_enabled() const;
  void fit();
};

extern TI_DLL_EXPORT CompileConfig default_compile_config;

}  // namespace taichi::lang
