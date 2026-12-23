"""Cold definition acquisition shared by source and compiled host callables.

Only syntax and diagnostic locations are cached. Scope values are read when a
specialization needs them; mutable AST nodes never escape into the template.
This is a producer-side boundary, independent of AOT packaging and executors.
"""

import ast
from dataclasses import dataclass
import inspect
import textwrap
from typing import Optional

from taichi_forge.lang._compile_profile import python_compile_profile_event
from taichi_forge.lang._wrap_inspect import getsourcefile, getsourcelines
from taichi_forge.lang.ast._ast_template import ASTTemplate


@dataclass(frozen=True)
class DefinitionTemplate:
    template: Optional[ASTTemplate]
    filename: str
    lines: list
    start_lineno: int
    source_info_cache: Optional[dict]


class CallableDefinition:
    def __init__(self, function, *, is_class):
        self.function = function
        self.compiled = getattr(function, "_taichi_compiled_template", None)
        self.is_class = self.compiled.is_class if self.compiled is not None else is_class
        self.signature = self.compiled.signature if self.compiled is not None else inspect.signature(function)
        self.cached_template = None

    def scope(self):
        if self.compiled is not None:
            return self.compiled.scope()
        result = self.function.__globals__.copy()
        if self.function.__closure__:
            result.update(
                (name, cell.cell_contents)
                for name, cell in zip(self.function.__code__.co_freevars, self.function.__closure__)
            )
        return result

    def acquire(self, *, cache):
        """Return fresh syntax and its common diagnostic/template metadata.

        Both adapters publish only a complete result. With caching disabled,
        use the freshly parsed/constructed tree directly, without cloning or
        retaining it. Profiling keeps the existing source/parse stage names.
        """
        prefix = f"python.frontend.{self.function.__name__}"
        definition = self.cached_template if cache else None
        if self.compiled is not None:
            with python_compile_profile_event(f"{prefix}.compiled_template"):
                if definition is None:
                    tree, lines = self.compiled.instantiate(self.function.__name__)
                    definition = self._result(tree, self.compiled.filename, lines, 1, cache)
                else:
                    tree = definition.template.instantiate()
        else:
            with python_compile_profile_event(f"{prefix}.source"):
                if definition is None:
                    filename = getsourcefile(self.function)
                    lines, start = getsourcelines(self.function)
                    lines = [textwrap.fill(line, tabsize=4, width=9999) for line in lines]
                    source = textwrap.dedent("\n".join(lines))
            with python_compile_profile_event(f"{prefix}.ast_parse"):
                if definition is None:
                    tree = ast.parse(source)
                    tree.body[0].decorator_list = []
                    definition = self._result(tree, filename, lines, start, cache)
                else:
                    tree = definition.template.instantiate()
        if cache:
            self.cached_template = definition
        return tree, definition

    @staticmethod
    def _result(tree, filename, lines, start, cache):
        return DefinitionTemplate(ASTTemplate(tree) if cache else None, filename, lines, start, {} if cache else None)


def guarded_template_reads(definition, slots):
    """Find scalar slots whose every read is inside one static arm.

    Only direct tests of an unchanged template parameter qualify. A guard
    shared by nested uses is sufficient. Keep unreferenced parameters in the
    key too, since callers may use them as explicit specialization tokens.
    """
    tree, _ = definition.acquire(cache=True)
    function = definition.function
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return ()
    local = set(definition.signature.parameters) | set(function.__code__.co_freevars)

    def static_guard(test):
        if not (isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute)
                and test.func.attr == "static" and isinstance(test.func.value, ast.Name)
                and len(test.args) == 1 and not test.keywords and test.func.value.id not in local):
            return None
        condition = test.args[0]
        inverted = isinstance(condition, ast.UnaryOp) and isinstance(condition.op, ast.Not)
        if inverted:
            condition = condition.operand
        if isinstance(condition, ast.Name) and condition.id in slots:
            return test.func.value.id, condition.id, inverted
        return None

    reads = {}
    writes = set()
    pending = [(part, frozenset()) for part in tree.body[0].body]
    while pending:
        part, guards = pending.pop()
        if isinstance(part, (ast.FunctionDef, ast.ClassDef, ast.Lambda, ast.NamedExpr, ast.Import, ast.ImportFrom)):
            return ()
        if isinstance(part, ast.Name):
            if not isinstance(part.ctx, ast.Load):
                writes.add(part.id)
            elif part.id in slots:
                reads[part.id] = reads.get(part.id, guards) & guards
        guard = static_guard(part.test) if isinstance(part, ast.If) else None
        if guard is not None:
            module, flag, inverted = guard
            pending.append((part.test, guards))
            for taken, body in ((not inverted, part.body), (inverted, part.orelse)):
                arm = guards | {(module, flag, taken)}
                pending.extend((child, arm) for child in body)
            continue
        pending.extend((child, guards) for child in ast.iter_child_nodes(part))

    return tuple((module, slots[flag], taken, slots[name])
                 for name, guards in reads.items() for module, flag, taken in guards
                 if not writes.intersection((module, flag, name)))
