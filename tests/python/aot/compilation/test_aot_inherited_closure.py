"""Constructor inheritance must retain only reachable cold factory bindings."""

import importlib

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, load_package
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cold_factory_uses_receivers_of_its_constructor_frame(tmp_path, monkeypatch):
    package = tmp_path / 'inherited_factory_fixture'
    package.mkdir()
    (package / '__init__.py').write_text('from .base import Base, make\nfrom .derived import Camera, GridOnly\n')
    (package / 'base.py').write_text('''
import taichi_forge as ti

def make(field):
    @ti.kernel
    def upload(value: ti.i32):
        field[None] = value
    return upload

@ti.data_oriented
class Base:
    def __init__(self):
        self._allocate()
        self.upload = make(self.value)

    def _allocate(self):
        scope = ti.experimental.ResourceScope(self)
        scope.value = scope.field(ti.i32, shape=())
''')
    (package / 'derived.py').write_text('''
from .base import Base

class Projection:
    def __init__(self):
        super().__init__()

class Camera(Projection, Base):
    pass

class GridOnly(Base):
    def __init__(self):
        self._allocate()
''')
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(package.name)
    sdk = tmp_path / 'sdk'
    manifest = ti.aot.export_package(module, sdk, artifact_format='unified-bitcode-library')
    ti.reset()
    [bindings] = manifest['base']['closure_entries'].values()
    assert sorted(case['owner_type'] for case in bindings) == [
        'inherited_factory_fixture.base.Base',
        'inherited_factory_fixture.derived.Camera',
    ]
    assert len({case['symbol'] for case in bindings}) == 1
    with Runtime('cpu') as runtime, load_package(runtime, sdk) as code:
        camera, base = code.host.Camera(), code.host.Base()
        camera.upload(7)
        base.upload(-8)
        assert int(camera.value.to_numpy()) == 7
        assert int(base.value.to_numpy()) == -8
        # Same declaration and inherited allocation, no call to Base.__init__.
        grid = code.host.GridOnly()
        with pytest.raises(ValueError, match='declared source/type binding'):
            code.host.make(grid.value)
