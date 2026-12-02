"""Pure-runtime consumer: frontend and NumPy imports are forbidden throughout."""
from array import array
from contextlib import ExitStack, closing
import importlib.abc
import json
from pathlib import Path
import sys


class NoFrontend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("taichi", "taichi_forge", "numpy"):
            raise AssertionError(f"Unexpected frontend dependency: {fullname}")


sys.meta_path.insert(0, NoFrontend())
from taichi_forge_runtime.aot import Runtime, Scalar
from taichi_forge_runtime import _native


def main():
    path = Path(sys.argv[1])
    with ExitStack() as stack:
        runtime = stack.enter_context(Runtime("cpu"))
        module = stack.enter_context(runtime.load_module(path))
        first, second = module.kernel("first"), module.kernel("second")
        for value in (3, 8, -5):
            assert first.run(Scalar("i32", value)) == value + 1
            assert second.run(Scalar("i32", value)) == value + 10
        source, destination = [stack.enter_context(closing(runtime.ndarray("i32", 4))) for _ in range(2)]
        source.write(array("i", [1, 2, 3, 4]))
        destination.write(array("i", [10] * 4))
        kernel = module.kernel("references")
        kernel(source, destination)
        assert array("i", destination.read()).tolist() == [13, 14, 15, 16]
        with kernel.prepare(source, destination) as prepared:
            for _ in range(2):
                prepared.submit().wait()
        result = array("i", destination.read()).tolist()
        assert result == [19, 22, 25, 28]
        assert array("i", source.read()).tolist() == [1, 2, 3, 4]
        assert not {"taichi", "taichi_forge", "numpy"} & sys.modules.keys()
        print(json.dumps({"artifact": path.name, "runtime": _native.loaded_path(),
                          "real_func_returns": "passed", "references": result,
                          "prepared_replays": 2, "frontend_imported": False}))


if __name__ == "__main__":
    main()
