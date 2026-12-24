"""Finish projected Python independently of numerical entry emission."""

import ast
from contextlib import nullcontext
import hashlib
import io
import tokenize

# _module_syntax reserves the _forge_package_ identifier space. String
# literals may contain the same spelling, so only relocate Python NAME tokens.
_SLOT = "_forge_package_entry_slot_"


def host_source_index(directory):
    if directory is None:
        return nullcontext()
    from ..compilation.preflight_cache import PreflightIndex

    return PreflightIndex(directory, __file__)


def entry_slot(names, name):
    index = names.setdefault(name, len(names))
    return ast.Name(_SLOT + str(index), ast.Load())


class ProjectedHost:
    def __init__(self, module, tree, names, uses_algorithms, index):
        self.source = ast.unparse(tree) + "\n"
        self.names = tuple(names)
        self.uses_algorithms = uses_algorithms
        self.tree = tree if uses_algorithms else None

        def validate():
            compile(self.source, f"<projected-host:{module}>", "exec", dont_inherit=True)
            if not names:
                return []
            starts = [0]
            offsets = []
            for token in tokenize.generate_tokens(io.StringIO(self.source).readline):
                if token.type != tokenize.NAME or not token.string.startswith(_SLOT):
                    continue
                line, column = token.start
                while len(starts) < line:
                    starts.append(self.source.index("\n", starts[-1]) + 1)
                start = starts[line - 1] + column
                offsets.append([start, start + len(token.string), int(token.string[len(_SLOT):])])
            return offsets

        if index is None:
            self.offsets = validate()
        else:
            digest = hashlib.sha256(self.source.encode("utf8")).hexdigest()
            self.offsets = index.query("host-source/" + module, digest, validate)

    @classmethod
    def from_bound(cls, source, names, offsets):
        """Reuse the retained Host text with slots at their published offsets."""
        projected = cls.__new__(cls)
        projected.source, projected.names, projected.offsets = source, names, offsets
        projected.uses_algorithms, projected.tree = False, None
        return projected

    def bind(self, entries):
        if not self.offsets:
            return self.source
        pieces = []
        previous = 0
        for start, end, index in self.offsets:
            pieces.extend((self.source[previous:start], repr(entries[self.names[index]]["symbol"])))
            previous = end
        pieces.append(self.source[previous:])
        return "".join(pieces)
