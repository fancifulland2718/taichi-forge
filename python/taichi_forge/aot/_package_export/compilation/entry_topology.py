"""Build-local alternatives to lowering another package kernel body."""

from copy import copy

from taichi_forge.aot._component import (
    _Capture,
    _ComponentCandidateIndex,
    _DefinitionMissingResource,
    _FunctionDependencies,
    _used_template_signature,
)


class PackageCandidates(_ComponentCandidateIndex):
    """Keep normal candidates first, then consider a change of allocation source.

    The static pass identifies source choices. The actual call path can also
    consume a selector numerically, including in a retained helper. Such a
    selector stays in the ordinary static key.
    """

    def __init__(self):
        super().__init__()
        self._sources = _ComponentCandidateIndex()
        self._missing = _ComponentCandidateIndex()

    def add(self, code):
        super().add(code)
        if code.source_selectors:
            static = {k: v for k, v in code.static.items() if k not in code.source_selectors}
            self._sources.add_variant(code.static_templates, code.call_signature, code.resource_templates, static, code)

    def remember_missing(self, context):
        # In the same build the reached prefix needs no serialization or
        # source rediscovery. Keep dependency facts, never the failed IR.
        if context.fixed_groups or context.shared_arrays or context.lexical:
            return
        prefix = _FunctionDependencies(context.kernel, context)
        prefix.outlined_values = prefix.inline_functions = ()
        prefix.missing = context.missing_resource
        prefix.workspaces = tuple(context.workspaces)
        prefix.call_signature = _used_template_signature(context.call_signature, context.static_templates)
        self._missing.add(prefix)

    def alternative(self, component, owner, layouts, signature, resources):
        if self._missing.size:
            for prefix in self._missing.find(signature, resources, layouts):
                if not component.declarations.keys().isdisjoint(prefix.workspaces):
                    continue
                if not _DefinitionMissingResource.still_absent(component, prefix.missing, prefix):
                    continue
                if any(component._paths.get(k) != p for k, p in prefix.capture_paths.items()):
                    continue
                if (_Capture.dependency_mismatch(prefix, component, owner, layouts=layouts,
                                                 allocation_updates={}) is None
                        and layouts.matches_dense_access({"dense_access": prefix.dense_access.items()})):
                    raise _DefinitionMissingResource(prefix.missing, prefix, materialized=False)

        if self._sources.size and component._source_edges:
            for code in self._sources.find(signature, resources, layouts):
                changes = {}
                for name in code.source_selectors:
                    actual = layouts.static_value(name)
                    if actual != code.static[name]:
                        changes[name] = actual
                if changes and None not in changes.values():
                    bound = self._rebind(code, changes, component, owner, layouts)
                    if bound is not None:
                        return bound
        return None

    @staticmethod
    def _rebind(code, changes, component, owner, layouts):
        conditions = code.resource_conditions.copy()
        for slot, terms in code.resource_conditions.items():
            for name, _ in terms:
                if name in changes:
                    if component._source_edges.get(slot) != name:
                        return None
                    conditions[slot] = tuple((k, changes[k][1] if k in changes else v) for k, v in terms)

        # Only rebase the proven source guards. The existing descriptor
        # matcher still owns shape, access mode, alias and callable equality.
        view = copy(code)
        view.static = {**code.static, **changes}
        view.resource_conditions = conditions
        bound = view.rebind_dense_slots(component, owner, layouts=layouts)
        if bound is not None:
            # A new logical binding cannot supply the old family's receipt.
            bound._package_capture_digest = None
        return bound
