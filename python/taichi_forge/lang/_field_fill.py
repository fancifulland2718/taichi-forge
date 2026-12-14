"""Field fill shared by matrix and scalar fields."""


from taichi_forge.lang.impl import grouped
from taichi_forge.lang.kernel_impl import func
from taichi_forge.types.annotations import template


@func
def field_fill_taichi_scope(F: template(), val: template()):
    for I in grouped(F):
        F[I] = val
