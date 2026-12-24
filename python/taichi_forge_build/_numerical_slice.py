"""Private numerical inputs for a reference-qualified partial producer link."""

import ast
import importlib
import inspect
import json
import re
from pathlib import Path


_SYMBOL = re.compile(r"'([A-Za-z_][A-Za-z_0-9]*)'")


class SliceUnavailable(ValueError):
    """The selected declarations cannot be linked against this baseline."""


class NeedsCallerBuild(SliceUnavailable):
    """Retry the ordinary affected-entry action against the original baseline."""


class HostDeclarationQueries:
    """Results of successful Host queries on the same ordered declaration scope."""

    def __init__(self, builds, helper, sources, previous):
        self.helper = helper
        baseline, current = builds
        scope = [row[0] for row in sources]
        self.record = {"build": current, "scope": scope, "queries": []}
        self.previous = ()
        if previous and previous.get("build") == baseline and previous["scope"] == scope:
            self.previous = previous["queries"]

    def discover(self, analyze, sources, imported, receivers, guards, inventory):
        # Input resolution can restart after a schema changes. Replay its queries
        # in order, so an intermediate resource domain never supplies a later one.
        queries = self.record["queries"]
        functions = {(fn.__module__, fn.__qualname__): fn for fn in receivers or ()}
        names = sorted(functions)
        if inventory is not None:
            key = ["inventory", *inventory]
        else:
            key = ["receivers" if guards is None else "guards", [list(n) for n in names]]
        unique = receivers is None or len(names) == len(receivers)
        if unique and len(queries) < len(self.previous):
            previous = self.previous[len(queries)]
            if previous is not None and previous[0] == key and self.helper not in previous[-1]:
                queries.append(previous)
                if inventory is not None:
                    return {(owner, tuple(path)) for owner, path in previous[1]}, []
                for name, values in zip(names, previous[1]):
                    receivers[functions[name]].update(map(tuple, values))
                for name, owner, conditions in previous[2]:
                    guards[functions[tuple(name)], owner] = set(conditions)
                return {}, []
        self.previous = ()
        consulted = set()
        result = analyze(sources, imported, preparation_receivers=receivers, preparation_guards=guards,
                         resource_inventory=inventory, consulted=consulted)
        # A recording graph may inspect numerical bodies while deriving its
        # resource inventory. A typed caller alone cannot prove that query reusable.
        dependencies = sorted({f"{fn.__module__}.{fn.__qualname__}" for fn in consulted if inspect.isfunction(fn)})
        if not unique or result[1]:
            queries.append(None)
        elif inventory is not None:
            queries.append([key, sorted(result[0]), dependencies])
        else:
            queries.append([key, [sorted(receivers[functions[n]]) for n in names],
                            sorted(([fn.__module__, fn.__qualname__], owner, sorted(values))
                                   for (fn, owner), values in (guards or {}).items()), dependencies])
        return result


class NumericalSlice:
    def __init__(self, baseline, modules, definitions, template_calls=None, retained_functions=None,
                 receiver_families=(), external_calls=False, package_roots=(), source_root=None,
                 host_query_builds=None, edited_helper=None, added_entries=False, replay=None, explicit_publication=False,
                 context_imports=None):
        self.host = Path(baseline) / "host"
        self.modules = frozenset(modules)
        self.definitions = None if definitions is None else frozenset(definitions)
        self.template_calls = template_calls
        self.retained_functions = retained_functions
        self.receiver_families = receiver_families
        self.external_calls = external_calls
        self.package_roots = package_roots
        self.explicit_publication = explicit_publication
        self.context_imports = context_imports
        self.source_root = source_root
        self.host_query_builds = host_query_builds
        self.edited_helper = edited_helper
        self.added_entries = added_entries
        self.replay = replay

    def family_roots(self, imported):
        """Select concrete consumers after ordinary discovery has loaded all classes."""
        owners = {}
        for name in self.receiver_families:
            module, cls, method = name.rsplit(".", 2)
            owner = vars(imported[module]).get(cls) if module in imported else None
            if not isinstance(owner, type):
                raise SliceUnavailable("Missing declaring class for " + name)
            owners[owner, method] = inspect.getattr_static(owner, method)
        modules, definitions = set(self.modules), set(self.definitions)
        for module, namespace in imported.items():
            for cls in vars(namespace).values():
                if not isinstance(cls, type) or cls.__module__ != module:
                    continue
                for (owner, method), wrapper in owners.items():
                    if owner in cls.__mro__ and inspect.getattr_static(cls, method, None) is wrapper:
                        modules.add(module)
                        definitions.add(f"{module}.{cls.__name__}.{method}")
        self.modules, self.definitions = frozenset(modules), frozenset(definitions)
        if not self.external_calls and all(len(inspect.signature(w).parameters) == 1 for w in owners.values()):
            return [imported[m] for m in sorted(modules)]
        return None

    def method_receivers(self, imported):
        """Project bound method identities while the discovered classes are live."""
        methods = {}
        for name in sorted(self.definitions or ()):
            parts = name.rsplit(".", 2)
            if len(parts) != 3 or parts[0] not in imported:
                continue
            module, cls, method = parts
            owner = vars(imported[module]).get(cls)
            if not isinstance(owner, type):
                continue
            wrapper = inspect.getattr_static(owner, method, None)
            if inspect.getattr_static(wrapper, "_is_classkernel", False) is not True:
                continue
            primal = getattr(wrapper, "_primal", None)
            if primal is not None and getattr(primal, "template_slot_locations", None) == [0]:
                methods[owner, method] = name, wrapper

        # A matching attribute name or even a copied wrapper on an unrelated
        # class is not evidence of inheritance. Record only actual MRO edges
        # retaining the very same implementation, never process-local ids.
        receivers = {name: [] for name, _ in methods.values()}
        for (owner, method), (name, wrapper) in methods.items():
            for base in owner.__mro__[1:]:
                parent = methods.get((base, method))
                if parent is not None and parent[1] is wrapper:
                    receivers[parent[0]].append(name)
        return receivers

    def select_sources(self, sources, function_inputs, factory_calls, owner_graph):
        if self.definitions is None:
            # A Host call can introduce a typed specialization on a receiver in
            # an imported module. Check the resolved declaration domain before
            # skipping that module's code generation.
            shared = {name for name, *_ in sources} - self.modules

            def shared_owner(owner):
                # Discovery keys a receiver by its source module and declared
                # class. Importing a package initializer does not visit every
                # sibling module below that package.
                return owner.rpartition(".")[0] in shared

            if any(calls and shared_owner(owner) for owner, calls in factory_calls.items()):
                raise SliceUnavailable("Imported receiver uses a factory-generated kernel")

            def key(identity, owner, receiver, values, resources, inputs, fields):
                return json.dumps([identity, owner, receiver, values, resources, inputs, fields], sort_keys=True)

            prior = {key(identity, owner, row["receiver"], c["values"], c.get("resources", {}),
                         c.get("inputs", {}), c.get("fields", {}))
                     for identity, row in self.retained_functions.items()
                     for owner, cases in row["owners"].items() if shared_owner(owner) for c in cases}

            def domain(inputs, field_type):
                result = set()
                for owner, calls in inputs.items():
                    if shared_owner(owner):
                        for call in calls:
                            fields = {k: field_type(v["owner_type"], v["path"])
                                      if "owner_type" in v else v for k, v in call["field_inputs"].items()}
                            result.add(key(call["definition"], owner, call["receiver"], call["templates"],
                                           call["resources"], call["owner_inputs"], fields))
                return result

            current = domain(function_inputs, owner_graph.input_field_type if owner_graph else None)
            if current < prior and self.package_roots:
                # Other public roots may supply the apparently missing calls.
                # Resolve declarations only. Keep Host projection, captures,
                # LLVM emission and linking scoped to the edited root.
                current = self._package_call_domain(owner_graph, domain)
            if current != prior:
                raise SliceUnavailable("Changed or shared template calls outside the selected root")
        return [source for source in sources if source[0] in self.modules]

    def _package_call_domain(self, local_graph, domain):
        from ._build_log import build_log
        from taichi_forge.aot._package import _preflight_package
        from taichi_forge.aot._package_export.owners.owner_graph import OwnerGraph
        from taichi_forge.aot._unified_package import _preflight_gc
        from taichi_forge.lang import impl

        runtime = impl.get_runtime()
        program = runtime.prog
        log = build_log("shared declarations")
        if log:
            log.stage("resolve callers outside the selected root")
        with _preflight_gc():
            roots = [importlib.import_module(name) for name in self.package_roots]
            sources, _, _, _, imported, _, inputs, _, _, _ = _preflight_package(
                roots, arch=local_graph.module._arch, source_root=self.source_root, portable=True)
            # Most calls carry their full ABI. Build a package-wide owner
            # graph only when a call actually refers to a declared field.
            graph = None

            def field_type(owner, path):
                nonlocal graph
                if graph is None:
                    graph = OwnerGraph(sources, imported, local_graph.module, field_trees=local_graph.field_trees)
                return graph.input_field_type(owner, path)

            result = domain(inputs, field_type)
        if runtime is not impl.get_runtime() or runtime.prog is not program or runtime.get_num_compiled_functions():
            raise SliceUnavailable("Package declaration resolution changed the producer runtime or executed a kernel")
        if log:
            log.finish()
        return result

    def needs(self, module, definition):
        return (self.definitions is None or module + "." + definition["name"] in self.definitions
                or definition.get("function_identity") in self.definitions
                or definition.get("closure_identity") in self.definitions)

    def previous_host(self, name, relative):
        from taichi_forge.aot._package_export.sources.host_source import ProjectedHost

        names, offsets, version, only, requirements = self.replay["sources"][name]["host"]
        source = (self.host / relative).read_bytes().decode("utf8")
        # Offsets are relative to the unbound template. Retain the text
        # between slots and account for the actual previous symbol widths.
        positions = []
        shift = 0
        for start, end, slot in offsets:
            match = _SYMBOL.match(source, start + shift)
            if not match:
                raise SliceUnavailable(f"Missing retained Host slot in {relative}")
            positions.append((match.start(), match.end(), slot))
            shift = match.end() - end
        return ProjectedHost.from_bound(source, names, positions), version, only, requirements

    def retained_host_entries(self, projected, planned, relative):
        if self.definitions is None or (self.template_calls is None and planned.issuperset(projected.names)):
            return {}
        # Recover only the unvisited slots from the previously published Host
        # template. Compare every intervening literal, including its suffix.
        previous = projected.source if self.replay else (self.host / relative).read_bytes().decode("utf8")
        if self.added_entries:
            from ._host_arguments import kernel_bindings

            prior = kernel_bindings(ast.parse(previous).body)
            missing = set(projected.names) - planned
            if missing <= prior.keys():
                return {n: {"symbol": prior[n]} for n in missing}
        old_pos = new_pos = 0
        prior = {}
        for start, end, slot in projected.offsets:
            literal = projected.source[new_pos:start]
            if not previous.startswith(literal, old_pos):
                raise SliceUnavailable(f"Projected Host changed in {relative}")
            match = _SYMBOL.match(previous, old_pos + len(literal))
            if match is None:
                raise SliceUnavailable(f"Missing previously linked Host slot in {relative}")
            name = projected.names[slot]
            if prior.setdefault(name, match[1]) != match[1]:
                raise SliceUnavailable(f"Inconsistent previously linked Host slot {name} in {relative}")
            old_pos, new_pos = match.end(), end
        if previous[old_pos:] != projected.source[new_pos:]:
            raise SliceUnavailable(f"Projected Host changed in {relative}")
        return {n: {"symbol": s} for n, s in prior.items() if n not in planned}
