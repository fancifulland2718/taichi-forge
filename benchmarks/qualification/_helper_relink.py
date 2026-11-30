"""Relink a trial for independent reference qualification."""
from taichi_forge_build._helper_relink import (
    _family_symbol, affected_entries, numerical_actions, replacement_symbols, standalone_entry,
)
from taichi_forge_build._unified_relink import (
    View, _capture_signature, _linked_signatures, _same_array_slots, dependency_index, encoded,
    link_replacements, source_module,
)


def relink(old, part, definitions, deps, current_deps, helpers, out, *, kernel=None):
    mapping, targets = replacement_symbols(old, part, definitions, deps, current_deps, helpers, kernel=kernel)
    modules = {h.rpartition(".")[0] for h in helpers}
    if kernel:
        modules.add(source_module(old.manifest, kernel))
    link_replacements(old, part, mapping, targets, modules, out, deps, current_deps)
    return mapping
