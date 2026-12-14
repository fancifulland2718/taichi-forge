"""Compatibility imports for Taichi 1.7 mesh and patcher code."""
from taichi_forge.geometry._mesh import Mesh as Mesh
from taichi_forge.geometry._mesh.native import (
    ConvType as ConvType,
)
from taichi_forge.geometry._mesh.native import (
    MeshAttrType as MeshAttrType,
)
from taichi_forge.geometry._mesh.native import (
    MeshBuilder as MeshBuilder,
)
from taichi_forge.geometry._mesh.native import (
    MeshElement as MeshElement,
)
from taichi_forge.geometry._mesh.native import (
    MeshElementField as MeshElementField,
)
from taichi_forge.geometry._mesh.native import (
    MeshElementFieldProxy as MeshElementFieldProxy,
)
from taichi_forge.geometry._mesh.native import (
    MeshElementType as MeshElementType,
)
from taichi_forge.geometry._mesh.native import (
    MeshInstance as MeshInstance,
)
from taichi_forge.geometry._mesh.native import (
    MeshMetadata as MeshMetadata,
)
from taichi_forge.geometry._mesh.native import (
    MeshRelationAccessProxy as MeshRelationAccessProxy,
)
from taichi_forge.geometry._mesh.native import (
    MeshRelationType as MeshRelationType,
)
from taichi_forge.geometry._mesh.native import (
    MeshReorderedMatrixFieldProxy as MeshReorderedMatrixFieldProxy,
)
from taichi_forge.geometry._mesh.native import (
    MeshReorderedScalarFieldProxy as MeshReorderedScalarFieldProxy,
)
from taichi_forge.geometry._mesh.native import (
    MeshTopology as MeshTopology,
)
from taichi_forge.geometry._mesh.native import (
    _MeshReorderedTransfers as _MeshReorderedTransfers,
)
from taichi_forge.geometry._mesh.native import (
    _TetMesh as _TetMesh,
)
from taichi_forge.geometry._mesh.native import (
    _TriMesh as _TriMesh,
)
from taichi_forge.geometry._mesh.native import (
    element_order as element_order,
)
from taichi_forge.geometry._mesh.native import (
    element_type_name as element_type_name,
)
from taichi_forge.geometry._mesh.native import (
    from_end_element_order as from_end_element_order,
)
from taichi_forge.geometry._mesh.native import (
    inverse_relation as inverse_relation,
)
from taichi_forge.geometry._mesh.native import (
    relation_by_orders as relation_by_orders,
)
from taichi_forge.geometry._mesh.native import (
    to_end_element_order as to_end_element_order,
)

__all__ = ["Mesh", "MeshInstance"]
