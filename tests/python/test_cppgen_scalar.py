from types import SimpleNamespace

import pytest

import taichi_forge as ti
from taichi_forge._ti_module import cppgen
from taichi_forge.aot.conventions.gfxruntime140 import dr, sr
from tests import test_utils


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("dtype", ["u32", "i64", "u64", "f64"])
def test_cppgen_scalar_width(dtype, named):
    arg = sr.ArgumentScalar("bias", sr.DataType[dtype])
    lines = "\n".join(cppgen.generate_scalar_assign("Update", 1, "bias", arg, named))
    target = "args_[1].argument" if named else "args_[1]"
    assert f"{target}.value.scalar.type = TI_DATA_TYPE_{dtype.upper()}" in lines
    assert f"std::memcpy(&{target}.value.scalar.value" in lines


def test_legacy_return_metadata():
    attr = dict(dtype=1, element_shape=[], field_dim=0, format=0, is_array=False, offset_in_mem=0, stride=0)
    ctx = dr.ContextAttributes(dict(arg_attribs_vec_=[], args_bytes_=0, arr_access=[],
                                    ret_attribs_vec_=[dict(key=[0], value=attr)], rets_bytes_=4))
    assert ctx.ret_attribs_vec_[0].index == 0
    assert ctx.ret_attribs_vec_[0].dtype == 1


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_cli_uses_public_name_and_actual_return_layout(tmp_path, monkeypatch):
    from taichi_forge._ti_module import module
    from taichi_forge.aot.conventions.gfxruntime140 import GfxRuntime140

    script = tmp_path / "source.py"
    script.write_text(
        "import taichi_forge as ti\n"
        "@ti.aot.export_as('translate')\n"
        "@ti.kernel\n"
        "def move(x: ti.f32) -> ti.f32:\n"
        "    return x + 1.0\n"
    )
    output = tmp_path / "demo"
    monkeypatch.setattr(module, "_aot_kernels", [])
    from taichi_forge.aot import _export

    monkeypatch.setattr(_export, "_aot_kernels", module._aot_kernels)
    module.module_build_impl(SimpleNamespace(SOURCE=str(script), output=str(output)))
    model = GfxRuntime140.from_module(str(output))
    header = "\n".join(cppgen.generate_header(model, "demo", "", None))
    assert "get_kernel_translate()" in header
    assert "get_kernel_move()" not in header
    assert "float launch_with_result()" in header
