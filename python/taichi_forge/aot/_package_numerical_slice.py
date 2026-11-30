"""Private numerical inputs for a reference-qualified partial producer link."""

from pathlib import Path
import re


_SYMBOL = re.compile(r"'([A-Za-z_][A-Za-z_0-9]*)'")


class NumericalSlice:
    def __init__(self, baseline, modules, definitions, template_calls=None):
        self.host = Path(baseline) / "host"
        self.modules = frozenset(modules)
        self.definitions = frozenset(definitions)
        self.template_calls = template_calls

    def needs(self, module, definition):
        return (module + "." + definition["name"] in self.definitions
                or definition.get("function_identity") in self.definitions
                or definition.get("closure_identity") in self.definitions)

    def bind_host(self, projected, entries, relative):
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
                raise ValueError(f"Projected Host changed in {relative}")
            match = _SYMBOL.match(previous, old_pos + len(literal))
            if match is None:
                raise ValueError(f"Missing previously linked Host slot in {relative}")
            name = projected.names[slot]
            if prior.setdefault(name, match[1]) != match[1]:
                raise ValueError(f"Inconsistent previously linked Host slot {name} in {relative}")
            old_pos, new_pos = match.end(), end
        if previous[old_pos:] != projected.source[new_pos:]:
            raise ValueError(f"Projected Host changed in {relative}")
        return projected.bind({**{n: {"symbol": s} for n, s in prior.items()}, **entries})
