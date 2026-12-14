"""Compare the migrated Python call surfaces with an installed taichi==1.7.4.

Only parse upstream source. Never initialize a second runtime in this process.
"""

import ast
import importlib.metadata as metadata
import inspect

import taichi_forge as ti


def compare():
    ref = metadata.distribution("taichi")
    if ref.version != "1.7.4":
        raise RuntimeError(
            "This audit needs the taichi 1.7.4 source distribution or wheel installed"
        )
    checked = []

    def check(fn, obj, owner):
        key = f"{owner}.{fn.name}"
        if isinstance(obj, property):
            obj = obj.fget
        if isinstance(obj, (classmethod, staticmethod)):
            obj = obj.__func__
        sig = inspect.signature(obj)
        args = fn.args
        names = [p.arg for p in args.posonlyargs + args.args]
        kinds = inspect.Parameter
        expected = [kinds.POSITIONAL_ONLY] * len(args.posonlyargs) + [
            kinds.POSITIONAL_OR_KEYWORD
        ] * len(args.args)
        optional = set(names[len(names) - len(args.defaults) :])
        if args.vararg:
            names.append(args.vararg.arg)
            expected.append(kinds.VAR_POSITIONAL)
        for p, d in zip(args.kwonlyargs, args.kw_defaults):
            names.append(p.arg)
            expected.append(kinds.KEYWORD_ONLY)
            if d is not None:
                optional.add(p.arg)
        if args.kwarg:
            names.append(args.kwarg.arg)
            expected.append(kinds.VAR_KEYWORD)
        if key == "Mesh.__init__":
            sig.bind(object())  # Legacy namespace construction.
            assert all(
                p.default is not kinds.empty for p in list(sig.parameters.values())[1:]
            )
        else:
            assert list(sig.parameters) == names, (key, names, sig)
            assert [p.kind for p in sig.parameters.values()] == expected, (key, sig)
            assert {
                p.name for p in sig.parameters.values() if p.default is not kinds.empty
            } == optional, (key, sig)
        checked.append(key)

    def nodes(file):
        return ast.parse(
            ref.locate_file("taichi/" + file).read_text(encoding="utf8")
        ).body

    def check_class(node, cls):
        for method in node.body:
            if isinstance(method, ast.FunctionDef):
                check(method, inspect.getattr_static(cls, method.name), node.name)

    for node in nodes("lang/mesh.py"):
        if isinstance(node, ast.ClassDef):
            cls = getattr(ti.lang.mesh, node.name)
            assert cls.__module__.startswith("taichi_forge.geometry.")
            check_class(node, cls)
        elif isinstance(node, ast.FunctionDef):
            check(node, getattr(ti.lang.mesh, node.name), "lang.mesh")

    for path, old, new, names in [
        ("lang/misc.py", ti, ti.geometry, {"mesh_local", "mesh_patch_idx"}),
        (
            "_funcs.py",
            ti,
            ti.linalg,
            {"solve", "svd", "polar_decompose", "eig", "sym_eig"},
        ),
        ("_funcs.py", ti, ti.math, {"randn"}),
        (
            "math/mathimpl.py",
            ti.math,
            ti.math.rotation,
            {"rot_by_axis", "rot_yaw_pitch_roll", "rotation2d", "rotation3d"},
        ),
        (
            "algorithms/_algorithms.py",
            ti.algorithms._algorithms,
            ti.algorithms,
            {"PrefixSumExecutor", "parallel_sort"},
        ),
    ]:
        for node in nodes(path):
            if (
                not isinstance(node, (ast.FunctionDef, ast.ClassDef))
                or node.name not in names
            ):
                continue
            target = getattr(new, node.name)
            assert target is getattr(old, node.name)
            if isinstance(node, ast.ClassDef):
                check_class(node, target)
            else:
                check(node, target, new.__name__)
            names.remove(node.name)
        assert not names, (path, names)
    print(
        f"Matched {len(checked)} call signatures and properties against taichi {ref.version}"
    )


if __name__ == "__main__":
    compare()
