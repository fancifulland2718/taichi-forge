import taichi_forge as ti
from taichi_forge._lib import core
from taichi_forge.lang import impl


def test_frontend_defaults_and_direct_assignments(monkeypatch):
    for name in ("COMPILE_TIER", "ADVANCED_OPTIMIZATION", "FULL_SIMPLIFY_GLOBAL_ITER_CAP"):
        monkeypatch.delenv("TI_" + name, raising=False)
    ti.init(arch=ti.cpu, _test_mode=True)
    cfg = impl.default_cfg()
    sources = core._get_compile_option_sources(cfg)
    assert sources["compile_tier"] == "frontend_default"
    assert sources["advanced_optimization"] == "derived"
    assert sources["full_simplify_global_iter_cap"] == "unspecified"
    cfg.full_simplify_global_iter_cap = 1
    cfg.advanced_optimization = False
    cfg.llvm_opt_level = 0
    sources = core._get_compile_option_sources(cfg)
    for name in ("full_simplify_global_iter_cap", "advanced_optimization", "llvm_opt_level"):
        assert sources[name] == "direct_assignment"
    ti.reset()


def test_keyword_environment_precedence_preserves_false_and_zero(monkeypatch):
    monkeypatch.setenv("TI_COMPILE_TIER", "full")
    monkeypatch.setenv("TI_ADVANCED_OPTIMIZATION", "1")
    monkeypatch.setenv("TI_LLVM_OPT_LEVEL", "0")
    monkeypatch.setenv("TI_FULL_SIMPLIFY_GLOBAL_ITER_CAP", "1")
    ti.init(arch=ti.cpu, advanced_optimization=False, _test_mode=True)
    cfg = impl.default_cfg()
    sources = core._get_compile_option_sources(cfg)
    assert cfg.compile_tier == "full"
    assert cfg.advanced_optimization is False
    assert cfg.llvm_opt_level == 0
    assert cfg.full_simplify_global_iter_cap == 1
    assert sources["advanced_optimization"] == "init_keyword"
    for name in ("compile_tier", "llvm_opt_level", "full_simplify_global_iter_cap"):
        assert sources[name] == "environment"
    ti.reset()


def test_fast_math_follows_selected_backend(monkeypatch):
    from taichi_forge.lang import misc

    monkeypatch.delenv("TI_FAST_MATH", raising=False)
    monkeypatch.delenv("TI_ARCH", raising=False)
    monkeypatch.setattr(misc, "is_arch_supported", lambda arch: arch == ti.cpu)
    try:
        for arch in (None, ti.cpu):
            ti.init(arch=arch, _test_mode=True)
            cfg = impl.default_cfg()
            assert cfg.arch == ti.cpu
            assert cfg.fast_math is False
            assert core._get_compile_option_sources(cfg)["fast_math"] == "derived"

        # Choose a GPU without creating a device. A previous CPU init must
        # leave the original backend default and its provenance intact.
        monkeypatch.setattr(misc, "is_arch_supported", lambda arch: True)
        for arch in (ti.cuda, ti.vulkan):
            ti.init(arch=arch, _test_mode=True)
            cfg = impl.default_cfg()
            assert cfg.arch == arch
            assert cfg.fast_math is True
            assert core._get_compile_option_sources(cfg)["fast_math"] == "unspecified"

        monkeypatch.setenv("TI_ARCH", ti.cpu.name)
        ti.init(_test_mode=True)
        assert impl.default_cfg().arch == ti.cpu
        assert impl.default_cfg().fast_math is False
    finally:
        ti.reset()


def test_cpu_fast_math_accepts_explicit_policy(monkeypatch):
    monkeypatch.delenv("TI_ARCH", raising=False)
    try:
        for enabled in (True, False):
            monkeypatch.setenv("TI_FAST_MATH", str(int(enabled)))
            ti.init(arch=ti.cpu, _test_mode=True)
            cfg = impl.default_cfg()
            assert cfg.fast_math is enabled
            assert core._get_compile_option_sources(cfg)["fast_math"] == "environment"
            ti.init(arch=ti.cpu, fast_math=not enabled, _test_mode=True)
            cfg = impl.default_cfg()
            assert cfg.fast_math is not enabled
            assert core._get_compile_option_sources(cfg)["fast_math"] == "init_keyword"
    finally:
        ti.reset()


def test_gpu_selection_stays_on_requested_devices(monkeypatch):
    from taichi_forge.lang import misc

    monkeypatch.delenv("TI_ARCH", raising=False)
    monkeypatch.setattr(misc, "is_arch_supported", lambda arch: arch in (ti.metal, ti.cpu))
    try:
        ti.init(arch=[ti.cuda, ti.metal], _test_mode=True)
        assert impl.default_cfg().arch == ti.metal
        # An explicit CPU candidate remains available to the caller.
        ti.init(arch=[ti.cuda, ti.cpu], _test_mode=True)
        assert impl.default_cfg().arch == ti.cpu
        assert impl.default_cfg().fast_math is False
    finally:
        ti.reset()
