"""Private numerical inputs for a reference-qualified partial producer link."""

from pathlib import Path
import inspect
import json
import re


_SYMBOL = re.compile(r"'([A-Za-z_][A-Za-z_0-9]*)'")


class SliceUnavailable(ValueError):
    """The selected declarations cannot be linked against this baseline."""


class NumericalSlice:
    def __init__(self, baseline, modules, definitions, template_calls=None, retained_functions=None,
                 receiver_families=(), external_calls=False):
        self.host = Path(baseline) / "host"
        self.modules = frozenset(modules)
        self.definitions = None if definitions is None else frozenset(definitions)
        self.template_calls = template_calls
        self.retained_functions = retained_functions
        self.receiver_families = receiver_families
        self.external_calls = external_calls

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

    def select_sources(self, sources, function_inputs, factory_calls, owner_graph):
        if self.definitions is None:
            # A Host call can introduce a typed specialization on a receiver in
            # an imported module. Check the resolved declaration domain before
            # skipping that module's code generation.
            shared = {name for name, *_ in sources} - self.modules

            def shared_owner(owner):
                while owner:
                    if owner in self.modules:
                        return False
                    if owner in shared:
                        return True
                    owner = owner.rpartition(".")[0]
                return False

            if any(calls and shared_owner(owner) for owner, calls in factory_calls.items()):
                raise SliceUnavailable("Imported receiver uses a factory-generated kernel")

            def key(identity, owner, receiver, values, resources, inputs, fields):
                return json.dumps([identity, owner, receiver, values, resources, inputs, fields], sort_keys=True)

            prior = {key(identity, owner, row["receiver"], c["values"], c.get("resources", {}),
                         c.get("inputs", {}), c.get("fields", {}))
                     for identity, row in self.retained_functions.items()
                     for owner, cases in row["owners"].items() if shared_owner(owner) for c in cases}
            current = set()
            for owner, calls in function_inputs.items():
                if shared_owner(owner):
                    for call in calls:
                        fields = {k: owner_graph.input_field_type(v["owner_type"], v["path"])
                                  if "owner_type" in v else v for k, v in call["field_inputs"].items()}
                        current.add(key(call["definition"], owner, call["receiver"], call["templates"],
                                        call["resources"], call["owner_inputs"], fields))
            if current != prior:
                raise SliceUnavailable("Changed or shared template calls outside the selected root")
        return [source for source in sources if source[0] in self.modules]

    def needs(self, module, definition):
        return (self.definitions is None or module + "." + definition["name"] in self.definitions
                or definition.get("function_identity") in self.definitions
                or definition.get("closure_identity") in self.definitions)

    def bind_host(self, projected, entries, relative):
        if self.definitions is None:
            return projected.bind(entries)
        if self.template_calls is None and all(name in entries for name in projected.names):
            return projected.bind(entries)
        # Recover only the unvisited slots from the previously published Host
        # template. Compare every intervening literal, including its suffix.
        previous = (self.host / relative).read_bytes().decode("utf8")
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
        return projected.bind({**{n: {"symbol": s} for n, s in prior.items()}, **entries})
