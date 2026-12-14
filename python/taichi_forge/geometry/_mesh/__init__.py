"""Mesh owns the public interface. Load device kernels only when a mesh is built."""
import json

import numpy as np

from taichi_forge import lang
from taichi_forge.lang import impl
from taichi_forge.types.compound_types import CompoundType

from .native import (
    MeshElementType,
    MeshInstance,
    MeshMetadata,
    MeshRelationType,
    _build_instance,
    relation_by_orders,
)


class Mesh:
    """A fixed triangle or tetrahedron topology with a vertex position binding.

    Pass host arrays to own a copy, or borrow a rank-one vec3f Field/Ndarray.
    Connectivity uses logical vertex IDs. Optional vertex_map[logical] gives
    the storage row shared by positions and attributes. Build a new Mesh when
    connectivity changes. The no-argument legacy metadata API remains available.
    """

    def __init__(self, vertices=None, elements=None, *, vertex_map=None):
        if vertices is None and elements is None and vertex_map is None:
            return  # Legacy namespace construction, e.g. Mesh().load_meta(...).
        from .._core.storage import _positions
        from .operations import _Topology

        self._positions = _positions(vertices)
        self._topology = _Topology(self._positions.shape[0], elements, vertex_map)

    @property
    def positions(self):
        return self._positions

    @property
    def cells(self):
        """Logical cell-to-vertex table, in input order."""
        return self._topology.cells

    @property
    def cell_indices(self):
        """Call mesh.cell_indices(i) in Taichi scope for four physical rows."""
        return self._topology.cell_indices

    @property
    def vertex_map(self):
        """Logical vertex ID to physical storage row."""
        return self._topology.vertex_map

    @property
    def vertex_cells(self):
        """CSR (offsets, incident element IDs) in logical vertex order."""
        return self._topology.vertex_cells

    @property
    def faces(self):
        """All unique tetrahedral faces, or the input triangles."""
        return self._topology.faces

    @property
    def boundary(self):
        """Oriented triangles incident to a single tetrahedron."""
        return self._topology.boundary

    def with_positions(self, vertices):
        """Bind another configuration without changing a captured kernel."""
        from .._core.storage import _positions

        other = type(self).__new__(type(self))
        other._topology = self._topology
        other._positions = _positions(vertices, self._topology.count)
        return other

    def vertex_field(self, dtype):
        """Allocate an ordinary Field in this mesh's vertex storage order."""
        if isinstance(dtype, CompoundType):
            return dtype.field(shape=self._topology.count)
        return impl.field(dtype, shape=self._topology.count)

    @classmethod
    def from_mesh_instance(cls, instance, positions=None):
        """Snapshot global CV or FV indices once, optionally borrowing live positions.

        A MeshTaichi attribute proxy already maps global vertex IDs. Do not
        apply its g2r map again. Without an attribute, use the file positions.
        """
        from .._core.storage import _positions

        if not isinstance(instance, MeshInstance):
            raise TypeError("expected a MeshInstance")
        if not lang.misc.is_extension_supported(impl.current_cfg().arch, lang.extension.mesh):
            raise RuntimeError("reading a MeshInstance requires ti.extension.mesh")
        order = 3 if MeshElementType.Cell in instance.fields else 2
        if MeshRelationType(relation_by_orders(order, 0)) not in instance.relation_set:
            raise ValueError("MeshInstance requires a cell or face to vertex relation")
        count = len(instance.cells if order == 3 else instance.faces)
        indices = np.empty((count, order + 1), dtype=np.int32)
        from .operations import _copy_connectivity

        _copy_connectivity(instance, order, indices)
        if positions is None:
            positions = instance.get_position_as_numpy()
        return cls(_positions(positions, len(instance.verts)), indices)

    @staticmethod
    def _create_instance(metadata: MeshMetadata) -> MeshInstance:
        """Create an unpopulated native model for external patchers."""
        return _build_instance(metadata)

    @staticmethod
    def load_meta(filename):
        with open(filename, "r") as fi:
            data = json.loads(fi.read())
        return MeshMetadata(data)

    @staticmethod
    def generate_meta(data):
        return MeshMetadata(data)
