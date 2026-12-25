"""Project existing resource declarations, never execute application constructors."""

import ast
import copy
import hashlib

from taichi_forge_runtime._dimensions import Extent, extent_dependencies, evaluate_extent
from ..sources.types import qualified_kind, project_tensor_axes, expand_local_type
from .fields import field_type_shape, field_order
from ..owners.contexts import resource_context_group

def _normalize_scope_aliases(constructor, kind):
    """Distinguish sequential local handles without changing their resources.

    Only unconditional ResourceScope assignments and proven resource contexts
    may reuse a local name. Other writes and captured locals keep the existing
    rejection path; they cannot be mistaken for a declaration namespace.
    """
    # A scope can initialize the owner's declaration registry without keeping
    # a Python handle. Give only unconditional standalone calls a local name
    # so they use the same owner/builder/initialization proof as assignments.
    names = {node.id for node in ast.walk(constructor) if isinstance(node, ast.Name)}
    names.update(node.arg for node in ast.walk(constructor) if isinstance(node, ast.arg))
    for index, statement in enumerate(constructor.body):
        if isinstance(statement, ast.Expr) and qualified_kind(statement.value, kind) == "experimental.ResourceScope":
            alias = f"_forge_scope_unused_{statement.lineno}_{statement.col_offset}"
            while alias in names:
                alias += "_"
            names.add(alias)
            statement.value._package_discarded_scope = True
            constructor.body[index] = ast.copy_location(
                ast.Assign([ast.Name(alias, ast.Store())], statement.value), statement
            )
    bindings = {}
    for statement in constructor.body:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and qualified_kind(statement.value, kind) == "experimental.ResourceScope"
        ):
            bindings.setdefault(statement.targets[0].id, []).append((statement, statement.targets[0]))
        elif getattr(statement, "_package_resource_context", None) is not None:
            target = statement.items[0].optional_vars
            bindings.setdefault(target.id, []).append((statement, target))
    nodes = list(ast.walk(constructor))
    nested = [
        node
        for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))
        and node is not constructor
    ]
    names = {node.id for node in nodes if isinstance(node, ast.Name)} | {
        node.arg for node in nodes if isinstance(node, ast.arg)
    }
    replacements = {}
    for name, statements in bindings.items():
        targets = {id(target) for _, target in statements}
        if (
            len(statements) < 2
            or any(
                isinstance(node, ast.Name)
                and node.id == name
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and id(node) not in targets
                or isinstance(node, ast.arg)
                and node.arg == name
                for node in nodes
            )
            or any(
                isinstance(node, ast.Name) and node.id == name or isinstance(node, ast.arg) and node.arg == name
                for child in nested
                for node in ast.walk(child)
            )
            or any(
                isinstance(node, (ast.Global, ast.Nonlocal))
                and name in node.names
                or isinstance(node, ast.alias)
                and (node.asname or node.name.split(".")[0]) == name
                or isinstance(
                    node,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                        ast.ClassDef,
                        ast.ExceptHandler,
                        ast.MatchAs,
                        ast.MatchStar,
                    ),
                )
                and node is not constructor
                and node.name == name
                or isinstance(node, ast.MatchMapping)
                and node.rest == name
                for node in nodes
            )
        ):
            continue
        for statement, target in statements[1:]:
            alias = f"_forge_scope_{statement.lineno}_{statement.col_offset}"
            while alias in names:
                alias += "_"
            names.add(alias)
            replacements[id(statement)] = name, alias, target
    if not replacements:
        return

    class Rename(ast.NodeTransformer):
        def __init__(self):
            self.current = {}

        def visit_Name(self, node):
            node.id = self.current.get(node.id, node.id)
            return node

    rename = Rename()
    for statement in constructor.body:
        replacement = replacements.get(id(statement))
        if replacement is not None:
            # The RHS observes the previous binding, just as ordinary Python.
            if isinstance(statement, ast.Assign):
                statement.value = rename.visit(statement.value)
            else:
                statement.items[0].context_expr = rename.visit(statement.items[0].context_expr)
            name, alias, target = replacement
            target.id = alias
            rename.current[name] = alias
            if isinstance(statement, ast.With):
                for child in statement.body:
                    rename.visit(child)
        else:
            rename.visit(statement)


def _normalize_field_loops(module, constructor, kind, fail, namespace):
    """Expand literal member declarations, never iterate model data or numerical code."""
    scope_bindings, context_bindings = [], []
    for node in ast.walk(constructor):
        if getattr(node, "_package_resource_context", None) is not None:
            context_bindings.append((node.items[0].optional_vars.id, {id(part) for part in ast.walk(node)}))
        if (
            isinstance(node, ast.Assign)
            and qualified_kind(node.value, kind) == "experimental.ResourceScope"
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            scope_bindings.append((node.targets[0].id, (node.lineno, node.col_offset)))

    # Record handles are declaration namespaces as well. Follow their lexical
    # source binding without reading the record or running its factory.
    root_scopes = {name for name, _ in scope_bindings + context_bindings}
    for node in sorted(ast.walk(constructor), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "record"
            and isinstance(node.value.func.value, ast.Name)
            and any(
                name == node.value.func.value.id and start <= (node.lineno, node.col_offset)
                for name, start in scope_bindings
            )
        ):
            scope_bindings.append((node.targets[0].id, (node.lineno, node.col_offset)))

    def scope_names_at(node):
        # A normal Host object may acquire a ResourceScope alias later in its
        # constructor. Only declarations after that binding (or within the
        # declaring resource context) belong to the resource projection.
        position = node.lineno, node.col_offset
        return {name for name, start in scope_bindings if start <= position} | {
            name for name, members in context_bindings if id(node) in members
        }

    from .storage_choices import normalize_storage_choices

    normalize_storage_choices(constructor, scope_names_at, lambda node, msg: fail(module, node, msg))

    shadowed = namespace.get("setattr", setattr) is not setattr or any(
        isinstance(n, ast.Name)
        and n.id == "setattr"
        and not isinstance(n.ctx, ast.Load)
        or isinstance(n, ast.arg)
        and n.arg == "setattr"
        or isinstance(n, ast.alias)
        and (n.asname or n.name.split(".")[0]) == "setattr"
        for n in ast.walk(constructor)
    )

    class Declarations(ast.NodeTransformer):
        def __init__(self):
            self.fields = set()

        def visit_Assign(self, node):
            scope_names = scope_names_at(node)
            target = node.targets[0] if len(node.targets) == 1 else None
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id in scope_names & root_scopes
            ):
                value = node.value
                if (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Attribute)
                    and isinstance(value.func.value, ast.Name)
                    and value.func.value.id in scope_names & root_scopes
                    and value.func.attr in ("field", "vector_field", "matrix_field", "struct_field")
                ):
                    self.fields.add(target.attr)
                elif (
                    isinstance(value, ast.Attribute)
                    and isinstance(value.value, ast.Name)
                    and value.value.id in scope_names & root_scopes
                    and value.attr in self.fields
                    and target.attr != value.attr
                ):
                    return ast.copy_location(
                        ast.Expr(
                            ast.Call(
                                ast.Attribute(copy.deepcopy(target.value), "borrow", ast.Load()),
                                [
                                    ast.Constant(target.attr),
                                    ast.Attribute(ast.Name("self", ast.Load()), value.attr, ast.Load()),
                                ],
                                [ast.keyword("source_scope", ast.Constant(True))],
                            )
                        ),
                        node,
                    )
            if not (len(node.targets) == 1 and isinstance(node.value, ast.IfExp)):
                return self.generic_visit(node)
            target, choice = node.targets[0], node.value
            if not (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id in scope_names
                and isinstance(choice.body, ast.Call)
                and isinstance(choice.body.func, ast.Attribute)
                and isinstance(choice.body.func.value, ast.Name)
                and choice.body.func.value.id == target.value.id
                and choice.body.func.attr in ("field", "vector_field", "matrix_field", "struct_field")
                and isinstance(choice.orelse, ast.Constant)
                and choice.orelse.value is None
            ):
                return self.generic_visit(node)
            present = ast.copy_location(ast.Assign([copy.deepcopy(target)], choice.body), node)
            absent = ast.copy_location(
                ast.Expr(
                    ast.Call(
                        ast.Attribute(copy.deepcopy(target.value), "record", ast.Load()),
                        [ast.Constant(target.attr), ast.Constant(None)],
                        [ast.keyword("optional", ast.Constant(True))],
                    )
                ),
                node,
            )
            return ast.copy_location(ast.If(choice.test, [present], [absent]), node)

        def visit_For(self, node):
            from .aliases import expand_alias_loop
            from .resource_rows import expand_field_rows

            scope_names = scope_names_at(node)
            rows = expand_field_rows(node, scope_names, constructor, namespace, lambda n, msg: fail(module, n, msg))
            if rows is not None:
                return rows
            aliases = expand_alias_loop(
                node, scope_names, constructor, namespace, lambda n, message: fail(module, n, message)
            )
            if aliases is not None:
                return aliases

            def declarations(body):
                return bool(body) and all(
                    isinstance(statement, ast.Expr)
                    and isinstance(statement.value, ast.Call)
                    and isinstance(statement.value.func, ast.Attribute)
                    and isinstance(statement.value.func.value, ast.Name)
                    and statement.value.func.value.id in scope_names
                    and statement.value.func.attr in ("static", "constant", "value", "dim", "borrow", "require_le")
                    or isinstance(statement, ast.If)
                    and declarations(statement.body)
                    and (not statement.orelse or declarations(statement.orelse))
                    for statement in body
                )

            if declarations(node.body):
                if node.orelse or not isinstance(node.target, ast.Name) or node.target.id in scope_names | {"self"}:
                    fail(module, node, "Declaration-name loop requires a single literal-name binding")
                try:
                    names = ast.literal_eval(node.iter)
                except (ValueError, TypeError):
                    from ..sources.constants import definition_names

                    names = definition_names(node.iter, namespace, constructor)
                if (
                    not isinstance(names, (tuple, list))
                    or not names
                    or any(type(name) is not str or not name.isidentifier() for name in names)
                    or len(set(names)) != len(names)
                ):
                    fail(module, node, "Declaration-name loop requires distinct fixed literal names")

                class Bind(ast.NodeTransformer):
                    def visit_Name(self, value):
                        return ast.copy_location(ast.Constant(member), value) if value.id == node.target.id else value

                    def visit_JoinedStr(self, value):
                        value = self.generic_visit(value)
                        parts = []
                        for part in value.values:
                            if isinstance(part, ast.Constant) and type(part.value) is str:
                                parts.append(part.value)
                            elif (
                                isinstance(part, ast.FormattedValue)
                                and isinstance(part.value, ast.Constant)
                                and type(part.value.value) is str
                                and part.conversion == -1
                                and part.format_spec is None
                            ):
                                parts.append(part.value.value)
                            else:
                                return value
                        return ast.copy_location(ast.Constant("".join(parts)), value)

                    def visit_Call(self, value):
                        value = self.generic_visit(value)
                        if (
                            isinstance(value.func, ast.Name)
                            and value.func.id == "getattr"
                            and len(value.args) == 2
                            and not value.keywords
                            and isinstance(value.args[1], ast.Constant)
                            and type(value.args[1].value) is str
                            and value.args[1].value.isidentifier()
                            and not value.args[1].value.startswith("__")
                        ):
                            if namespace.get("getattr", getattr) is not getattr or any(
                                isinstance(n, ast.Name)
                                and n.id == "getattr"
                                and not isinstance(n.ctx, ast.Load)
                                or isinstance(n, ast.arg)
                                and n.arg == "getattr"
                                or isinstance(n, ast.alias)
                                and (n.asname or n.name.split(".")[0]) == "getattr"
                                for n in ast.walk(constructor)
                            ):
                                fail(module, value, "Declaration member access requires the unshadowed getattr builtin")
                            return ast.copy_location(
                                ast.Attribute(value.args[0], value.args[1].value, ast.Load()), value
                            )
                        return value

                result = []
                for index, member in enumerate(names):
                    result.append(
                        ast.copy_location(ast.Assign([copy.deepcopy(node.target)], ast.Constant(member)), node)
                    )
                    for statement in node.body:
                        bound = ast.fix_missing_locations(Bind().visit(copy.deepcopy(statement)))
                        # A shared source line still denotes distinct binding
                        # sites. Keep relative ordering inside nested guards.
                        for part in ast.walk(bound):
                            if isinstance(part, (ast.expr, ast.stmt)):
                                part.col_offset += index + 1
                                part.end_col_offset = max(part.end_col_offset or 0, part.col_offset + 1)
                        result.append(bound)
                return result
            if (
                len(node.body) != 1
                or not isinstance(node.body[0], ast.Expr)
                or not isinstance(node.body[0].value, ast.Call)
            ):
                return self.generic_visit(node)
            call = node.body[0].value
            if not (
                isinstance(call.func, ast.Name)
                and call.func.id == "setattr"
                and len(call.args) == 3
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id in scope_names
            ):
                return self.generic_visit(node)
            receiver, name, allocation = call.args
            dimension_names = set()
            for part in ast.walk(allocation):
                if (
                    isinstance(part, ast.Call)
                    and isinstance(part.func, ast.Attribute)
                    and isinstance(part.func.value, ast.Name)
                    and part.func.value.id == receiver.id
                    and part.func.attr in ("dim", "parent_dim")
                    and len(part.args) == 1
                    and not part.keywords
                ):
                    dimension_names.update(id(item) for item in ast.walk(part.args[0]))
            alias = (
                isinstance(allocation, ast.Call)
                and isinstance(allocation.func, ast.Name)
                and allocation.func.id == "getattr"
                and len(allocation.args) == 2
                and not allocation.keywords
                and not any(
                    isinstance(n, ast.Name) and n.id == getattr(node.target, "id", None)
                    for n in ast.walk(allocation.args[0])
                )
            )
            if alias and (
                namespace.get("getattr", getattr) is not getattr
                or any(
                    isinstance(n, ast.Name)
                    and n.id == "getattr"
                    and not isinstance(n.ctx, ast.Load)
                    or isinstance(n, ast.arg)
                    and n.arg == "getattr"
                    or isinstance(n, ast.alias)
                    and (n.asname or n.name.split(".")[0]) == "getattr"
                    for n in ast.walk(constructor)
                )
            ):
                fail(module, allocation, "Field alias access requires the unshadowed getattr builtin")
            if (
                shadowed
                or call.keywords
                or node.orelse
                or not isinstance(node.target, ast.Name)
                or node.target.id in scope_names | {"self"}
                or not alias
                and (
                    not isinstance(allocation, ast.Call)
                    or not isinstance(allocation.func, ast.Attribute)
                    or not isinstance(allocation.func.value, ast.Name)
                    or allocation.func.value.id != receiver.id
                    or allocation.func.attr not in ("field", "vector_field", "matrix_field", "struct_field")
                    or any(
                        isinstance(n, ast.Name) and n.id == node.target.id and id(n) not in dimension_names
                        for n in ast.walk(allocation)
                    )
                )
            ):
                fail(module, node, "Field-name loop requires an unshadowed literal member declaration")
            try:
                members = ast.literal_eval(node.iter)
            except (ValueError, TypeError):
                from ..sources.constants import definition_names

                members = definition_names(node.iter, namespace, constructor)
            if not isinstance(members, (tuple, list)) or not members:
                fail(module, node.iter, "Field-name loop requires a fixed nonempty tuple/list")

            def member_name(expression, member):
                if isinstance(expression, ast.Name) and expression.id == node.target.id:
                    return member
                if isinstance(expression, ast.Constant) and type(expression.value) is str:
                    return expression.value
                if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Add):
                    return member_name(expression.left, member) + member_name(expression.right, member)
                if isinstance(expression, ast.JoinedStr):
                    return "".join(member_name(part, member) for part in expression.values)
                if (
                    isinstance(expression, ast.FormattedValue)
                    and expression.conversion == -1
                    and expression.format_spec is None
                ):
                    return member_name(expression.value, member)
                fail(module, expression, "Field-name loop requires a fixed string expression")

            names = []
            for item in members:
                if type(item) is not str:
                    fail(module, node.iter, "Field-name loop requires fixed string members")
                selected = member_name(name, item)
                if not (selected.isidentifier() and not selected.startswith("__") and selected not in names):
                    fail(module, name, "Field-name loop requires distinct non-mangled literal member names")
                names.append(selected)
            result = []
            for member, selected in zip(members, names):
                # Retain the ordinary loop variable's last value and original
                # allocation order. Only fixed declarations expand, not kernels.
                result.append(ast.copy_location(ast.Assign([copy.deepcopy(node.target)], ast.Constant(member)), node))
                if alias:
                    source = member_name(allocation.args[1], member)
                    if not source.isidentifier() or source.startswith("__"):
                        fail(module, allocation, "Field alias requires a non-mangled fixed source member")
                    # The ordinary scope assignment names an existing Field.
                    # Reuse source-scope borrow admission, layout and lifetime
                    # checks rather than declaring another allocation/ABI.
                    bound = ast.copy_location(
                        ast.Expr(
                            ast.Call(
                                ast.Attribute(copy.deepcopy(receiver), "borrow", ast.Load()),
                                [
                                    ast.Constant(selected),
                                    ast.Attribute(copy.deepcopy(allocation.args[0]), source, ast.Load()),
                                ],
                                [ast.keyword("source_scope", ast.Constant(True))],
                            )
                        ),
                        node.body[0],
                    )
                    ast.fix_missing_locations(bound)
                    for part in ast.walk(bound):
                        if isinstance(part, (ast.expr, ast.stmt)):
                            part.col_offset += len(result)
                            part.end_col_offset = max(part.end_col_offset or 0, part.col_offset + 1)
                    result.append(bound)
                    continue

                class BindDimensions(ast.NodeTransformer):
                    def visit_Call(self, value):
                        value = self.generic_visit(value)
                        if (
                            isinstance(value.func, ast.Attribute)
                            and isinstance(value.func.value, ast.Name)
                            and value.func.value.id == receiver.id
                            and value.func.attr in ("dim", "parent_dim")
                            and len(value.args) == 1
                            and not value.keywords
                            and any(isinstance(n, ast.Name) and n.id == node.target.id for n in ast.walk(value.args[0]))
                        ):
                            value.args[0] = ast.copy_location(
                                ast.Constant(member_name(value.args[0], member)), value.args[0]
                            )
                        return value

                bound_allocation = BindDimensions().visit(copy.deepcopy(allocation))
                result.append(
                    ast.copy_location(
                        ast.Assign([ast.Attribute(copy.deepcopy(receiver), selected, ast.Store())], bound_allocation),
                        node.body[0],
                    )
                )
            return result

    # Later owner/input passes revisit the same normalized tree. Synthesized
    # absent-record calls need locations too, not only their enclosing Expr.
    ast.fix_missing_locations(Declarations().visit(constructor))


def normalize_resource_declarations(module, constructor, kind, fail, namespace):
    from ..owners.function_inputs import invalidate_declaration_syntax

    invalidate_declaration_syntax(constructor)
    _normalize_scope_aliases(constructor, kind)
    _normalize_field_loops(module, constructor, kind, fail, namespace)


def _context_dimension_reads(constructor, contexts, operation, stores):
    """Bind repeated local dim names only inside their own allocation group."""
    if len(contexts) < 2:
        return {}
    from ..sources.constants import locally_bound

    assignments, reads = {}, {}
    for group in ast.walk(constructor):
        scope = contexts.get(id(group))
        if scope is None:
            continue
        # A with block does not create a Python scope. Require one direct
        # definition per group and use it only for subsequent allocations
        # in that same block. Never infer the binding after a conditional.
        local = {}
        for statement in group.body:
            if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                continue
            receiver, method = operation(statement.value)
            if receiver != scope:
                continue
            target = statement.targets[0]
            if method == "dim" and isinstance(target, ast.Name) and stores[target.id] > 1:
                local[target.id] = target
                assignments.setdefault(target.id, {})[scope] = target
            elif isinstance(target, ast.Attribute):
                for node in ast.walk(statement.value):
                    if isinstance(node, ast.Name) and node.id in local:
                        reads[node] = local[node.id]
    proven = {name for name, targets in assignments.items() if len(targets) == stores[name]
              and not locally_bound(constructor, name, ignore=targets.values())}
    return {node: target for node, target in reads.items() if node.id in proven}


def _choice_predicate(test, constructor, namespace, declarations, earlier):
    """Read a plain Host predicate without executing it or changing its call."""
    if not isinstance(test, ast.Call) and not (
        isinstance(test, ast.BoolOp) and any(isinstance(term, ast.Call) for term in test.values)
    ):
        return test

    import inspect
    from ..sources.constants import locally_bound
    from ..sources.factories import factory_source

    def project(call):
        if not isinstance(call.func, ast.Name) or locally_bound(constructor, call.func.id):
            return None
        function = namespace.get(call.func.id)
        if (
            not inspect.isfunction(function) or function.__closure__ or call.keywords
            or function.__qualname__ != function.__name__
            or "__wrapped__" in vars(function) or "__signature__" in vars(function)
        ):
            return None
        try:
            _, tree = factory_source(function)
        except (OSError, TypeError, SyntaxError):
            return None
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            return None
        definition = tree.body[0]
        args = definition.args
        params = [arg.arg for arg in (*args.posonlyargs, *args.args)]
        if (
            definition.decorator_list or len(definition.body) != 1
            or not isinstance(definition.body[0], ast.Return) or args.defaults
            or args.vararg or args.kwarg or args.kwonlyargs or len(params) != len(call.args)
        ):
            return None
        # Python reads ALL arguments before the function can short-circuit.
        # A single argument can use the enclosing expression's presence proof.
        # Multiple arguments must each be unconditional direct owner statics.
        if len(params) > 1:
            for arg in call.args:
                if not (isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name)
                        and arg.value.id == "self"):
                    return None
                prior = declarations.get(arg.attr, (earlier or {}).get(arg.attr))
                if not prior or prior.get("conditions"):
                    return None
        actual = dict(zip(params, call.args))
        result = definition.body[0].value
        terms = result.values if isinstance(result, ast.BoolOp) else (result,)
        values = []
        for term in terms:
            negate = isinstance(term, ast.UnaryOp) and isinstance(term.op, ast.Not)
            name = term.operand if negate else term
            if not isinstance(name, ast.Name) or name.id not in actual:
                return None
            value = actual.pop(name.id)
            if not isinstance(value, ast.Attribute):
                return None
            values.append(ast.UnaryOp(ast.Not(), value) if negate else value)
        if actual:
            return None
        return ast.BoolOp(result.op, values) if isinstance(result, ast.BoolOp) else values[0]

    if isinstance(test, ast.Call):
        return project(test) or test
    values = []
    for operand in test.values:
        replacement = project(operand) if isinstance(operand, ast.Call) else None
        if isinstance(replacement, ast.BoolOp) and type(replacement.op) is type(test.op):
            values.extend(replacement.values)
        else:
            values.append(replacement or operand)
    return ast.BoolOp(test.op, values)


def scope_declarations(
    module,
    constructor,
    kind,
    fail,
    namespace,
    earlier=None,
    *,
    owner_node=None,
    owner_class=None,
    initial_conditions=None,
    declaration_domains_only=False,
    declaration_constants_only=False,
):
    if constructor is None:
        return {}
    if declaration_domains_only or declaration_constants_only:
        from ..sources.targets import common_resource_schema, resource_views

        variants = {}
        for targets, branch in resource_views(constructor, module, kind, fail, namespace):
            spec = scope_declarations(
                module, branch, kind, fail, namespace, earlier, owner_node=owner_node, owner_class=owner_class,
                initial_conditions=initial_conditions, declaration_domains_only=declaration_domains_only,
                declaration_constants_only=declaration_constants_only)
            variants.update(dict.fromkeys(targets, spec))
        if variants:
            return common_resource_schema(variants, lambda message: fail(module, constructor, message))

    initial_conditions = initial_conditions or {}
    normalize_resource_declarations(module, constructor, kind, fail, namespace)
    scopes, declarations, allowed = {}, {}, set()
    scope_groups, builders = {}, {}
    contexts, context_bindings, context_stores = {}, {}, {}
    for statement in ast.walk(constructor):
        recipe = getattr(statement, "_package_resource_context", None)
        if recipe is None:
            continue
        target = statement.items[0].optional_vars
        scope = (target.id, statement.lineno, statement.col_offset)
        call = copy.deepcopy(recipe["call"])
        # The declared group belongs to this lexical scope. Its Host generator
        # still owns finalization, exception handling and external bookkeeping.
        call.lineno, call.col_offset = statement.lineno, statement.col_offset
        allocation = ast.copy_location(ast.Assign([statement.items[0].optional_vars], call), statement)
        group = resource_context_group(statement)
        scopes[scope], scope_groups[scope] = allocation, group
        builders[group] = dict(
            allocation=[statement.lineno, statement.col_offset],
            finalization=[statement.end_lineno + 1, statement.col_offset],
            context={k: v for k, v in recipe.items() if k != "call"},
        )
        contexts[id(statement)] = scope
        context_stores.setdefault(target.id, set()).add(id(target))
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and node.id == target.id:
                context_bindings[id(node)] = scope
    for node in ast.walk(constructor):
        if (
            isinstance(node, ast.Name)
            and node.id in context_stores
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and id(node) not in context_stores[node.id]
            or isinstance(node, ast.arg)
            and node.arg in context_stores
        ):
            fail(module, node, "Package ResourceScope aliases may only be rebound by distinct resource contexts")
    for statement in ast.walk(constructor):
        if not isinstance(statement, ast.Assign) or not isinstance(statement.value, ast.Call):
            continue
        call = statement.value
        if qualified_kind(call, kind) != "experimental.ResourceScope":
            continue
        if not (
            statement in constructor.body
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and len(call.args) == 1
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == "self"
        ):
            fail(module, statement, "Package ResourceScope requires one unconditional local scope for self")
        keywords = {item.arg: item.value for item in call.keywords}
        if len(keywords) != len(call.keywords) or set(keywords) - {"builder", "initialization"}:
            fail(module, call, "ResourceScope requires explicit builder/initialization arguments")
        policy = keywords.get("initialization", ast.Constant("consumer_explicit"))
        if not isinstance(policy, ast.Constant) or policy.value not in ("consumer_explicit", "zero"):
            fail(module, policy, "ResourceScope initialization requires its zero/consumer_explicit policy")
        builder = keywords.get("builder")
        if builder is not None:
            if not isinstance(builder, ast.Name):
                fail(module, builder, "ResourceScope builder requires a single local FieldsBuilder")
            allocations = [
                n
                for n in constructor.body
                if isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == builder.id
                and isinstance(n.value, ast.Call)
                and qualified_kind(n.value, kind) == "FieldsBuilder"
            ]
            if len(allocations) != 1 or allocations[0].value.args or allocations[0].value.keywords:
                fail(module, builder, "ResourceScope builder requires one unconditional FieldsBuilder allocation")
            allocation = allocations[0]
            uses = [n for n in ast.walk(constructor) if isinstance(n, ast.Name) and n.id == builder.id]
            finalizers = [
                n
                for n in constructor.body
                if isinstance(n, (ast.Expr, ast.Assign))
                and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Attribute)
                and isinstance(n.value.func.value, ast.Name)
                and n.value.func.value.id == builder.id
                and n.value.func.attr == "finalize"
                and not n.value.args
                and not n.value.keywords
            ]
            if len(finalizers) != 1 or not allocation.lineno < statement.lineno < finalizers[0].lineno:
                fail(module, call, "Declared FieldsBuilder must finalize once after its resource scopes")
            finalize = finalizers[0].value
            accepted = {id(allocation.targets[0]), id(finalize.func.value)}
            accepted.update(
                id(k.value)
                for n in ast.walk(constructor)
                if isinstance(n, ast.Call) and qualified_kind(n, kind) == "experimental.ResourceScope"
                for k in n.keywords
                if k.arg == "builder" and isinstance(k.value, ast.Name) and k.value.id == builder.id
            )
            if any(id(n) not in accepted for n in uses):
                fail(
                    module,
                    call,
                    "Explicit ResourceScope builders/initialization require further package support: "
                    "raw SNode construction or escaping/reassigned builders",
                )
            builders["builder_" + builder.id] = dict(
                allocation=[allocation.value.lineno, allocation.value.col_offset],
                finalization=[finalize.lineno, finalize.col_offset],
            )
        scope = statement.targets[0].id
        if (
            sum(
                isinstance(n, ast.Name) and n.id == scope and isinstance(n.ctx, ast.Store)
                for n in ast.walk(constructor)
            )
            != 1
        ):
            fail(module, statement, "Package ResourceScope aliases must not be reassigned")
        scopes[scope] = statement
        scope_groups[scope] = "builder_" + builder.id if builder is not None else "fields"
        if builder is None and (
            getattr(call, "_package_discarded_scope", False) or hasattr(call, "_package_child_registration")
        ):
            call._package_scope_initializer = True
    recognized_calls = {id(statement.value) for statement in scopes.values()}
    for node in ast.walk(constructor):
        if (
            isinstance(node, ast.Call)
            and qualified_kind(node, kind) == "experimental.ResourceScope"
            and id(node) not in recognized_calls
        ):
            fail(module, node, "ResourceScope construction requires one unconditional local assignment")
    if not scopes:
        return {}
    from taichi_forge.aot._component import _capture_id

    scope_paths = {key: () for key in scopes}
    record_calls = set()
    from ..owners.child_scopes import child_contract, unconditional_scope_statements
    # Records describe existing plain values, including frozen dataclasses.
    # Their constructors are never evaluated to discover numerical inputs.
    for statement in unconditional_scope_statements(constructor.body, contexts):
        if not isinstance(statement, ast.Assign) or not isinstance(statement.value, ast.Call):
            continue
        call = statement.value
        if not (
            isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and context_bindings.get(id(call.func.value), call.func.value.id) in scopes
            and call.func.attr in ("record", "child")
        ):
            continue
        parent = context_bindings.get(id(call.func.value), call.func.value.id)
        owning = call.func.attr == "child"
        if owning and scope_paths[parent]:
            fail(module, call, "An owned child requires its owning parent's resource scope")
        if not (
            len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and statement.targets[0].id not in scopes
            and len(call.args) == 2
            and (
                not call.keywords
                or not owning and len(call.keywords) == 1
                and call.keywords[0].arg == "optional"
                and isinstance(call.keywords[0].value, ast.Constant)
                and type(call.keywords[0].value.value) is bool
            )
            and isinstance(call.args[0], ast.Constant)
            and type(call.args[0].value) is str
            and call.args[0].value.isidentifier()
            and not call.args[0].value.startswith("__")
            and (statement.lineno, statement.col_offset) > (scopes[parent].lineno, scopes[parent].col_offset)
            and sum(
                isinstance(n, ast.Name)
                and n.id == statement.targets[0].id
                and isinstance(n.ctx, ast.Store)
                or isinstance(n, ast.arg)
                and n.arg == statement.targets[0].id
                for n in ast.walk(constructor)
            )
            == 1
        ):
            fail(module, statement, "Record declaration requires an unconditional unique alias and literal member name")
        alias = statement.targets[0].id
        path = (*scope_paths[parent], call.args[0].value)
        identity = _capture_id(path)
        if identity in declarations:
            fail(module, statement, "Record declaration cannot replace an existing member")
        spec = (child_contract(module, constructor, call, path[-1], namespace, fail)
                if owning else dict(kind="record", path=list(path)))
        if owning and initial_conditions:
            spec["conditions"] = dict(initial_conditions)
        declarations[identity] = dict(
            **spec,
            **({"optional": True} if call.keywords and call.keywords[0].value.value else {}),
            scope_allocation=[
                scopes[parent].value.lineno,
                scopes[parent].value.col_offset,
            ],
        )
        scopes[alias], scope_paths[alias] = statement, path
        scope_groups[alias] = scope_groups[parent]
        record_calls.add(id(call))
        allowed.add(id(call.func.value))
    scope_names = {key[0] if isinstance(key, tuple) else key for key in scopes}
    binding_inputs = {id(node) for statement in scopes.values() for node in ast.walk(statement.value)}
    for node in ast.walk(constructor):
        if id(node) in context_bindings:
            # Declaration AST normalization copies expressions. Retain the
            # proved lexical scope, not an object id that disappears on copy.
            node._package_context_binding = context_bindings[id(node)]

    def scope_binding(node):
        # Context variables retain Python's original names in emitted Host code.
        # Only declaration lookup distinguishes their lexical allocation sites.
        if not isinstance(node, ast.Name) or id(node) in binding_inputs:
            return None
        binding = context_bindings.get(id(node), getattr(node, "_package_context_binding", None))
        if binding in scopes:
            return binding
        declaration = scopes.get(node.id)
        if declaration is not None and (node.lineno, node.col_offset) >= (
            declaration.lineno,
            declaration.col_offset,
        ):
            return node.id
        return None

    def operation(node):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and scope_binding(node.func.value) in scopes
        ):
            return scope_binding(node.func.value), node.func.attr
        return None, None

    def add(name, spec, node):
        existing = declarations.get(name)
        if existing is not None and existing["kind"] == spec["kind"] == "owner":
            choices = existing.get("owner_alternatives", [existing])
            if any(
                not any(
                    key in spec.get("conditions", {}) and spec["conditions"][key] is not value
                    for key, value in prior.get("conditions", {}).items()
                )
                for prior in choices
            ):
                fail(module, node, "Child owner constructions require mutually exclusive declared guards")
            if "owner_alternatives" not in existing:
                existing["owner_alternatives"] = [dict(existing)]
            existing["owner_alternatives"].append(spec)
            existing["conditions"] = {
                key: value
                for key, value in existing.get("conditions", {}).items()
                if spec.get("conditions", {}).get(key) is value
            }
            return
        if existing is not None and existing["kind"] == spec["kind"] == "dimension":
            if existing.get("affects_plan") != spec.get("affects_plan"):
                fail(module, node, f"Conflicting dimension plan role {name!r}")
            # Two explicit groups may use the same owner count. Provenance of
            # its declaration does not create a different dimension value.
            if spec.get("expression"):
                if existing.get("expression") not in (None, spec["expression"]):
                    fail(module, node, f"Conflicting derived dimension {name!r}")
                if not existing.get("expression") and spec.get("conditions"):
                    existing["conditions"] = dict(spec["conditions"])
                existing["expression"] = spec["expression"]
            return
        if existing is not None and existing != spec:
            fail(module, node, f"Conflicting or repeated ResourceScope role for {name!r}")
        declarations[name] = spec

    def origin(scope):
        call = scopes[scope].value
        return [call.lineno, call.col_offset]

    def member(scope, name):
        return _capture_id((*scope_paths[scope], name))

    def member_spec(scope, name, **spec):
        return {**spec, **({"path": list((*scope_paths[scope], name))} if scope_paths[scope] else {})}

    source_aliases = {}

    def source_expression(node):
        class Forwarded(ast.NodeTransformer):
            def visit_Name(self, value):
                forwarded = getattr(value, "_package_forwarded_argument", None)
                return self.visit(copy.deepcopy(forwarded)) if forwarded is not None else value

            def visit_Attribute(self, value):
                if isinstance(value.value, ast.Name) and value.value.id == "self":
                    alias = source_aliases.get(value.attr)
                    if alias is not None and alias.lineno < getattr(value, "lineno", 0):
                        return copy.deepcopy(alias.value)
                return self.generic_visit(value)

        return ast.dump(Forwarded().visit(copy.deepcopy(node)), include_attributes=False)

    def dimension_source(scope, name):
        base = scopes[scope].value.args[1] if scope_paths[scope] else ast.Name("self", ast.Load())
        return source_expression(ast.Attribute(copy.deepcopy(base), name, ast.Load()))

    model_candidates, used_model_dimensions = {}, set()

    aliases, alias_conditions, placements = {}, {}, {}
    local_types = {}
    deferred_aliases, resolving_aliases, alias_checks = {}, set(), {}
    shape_aliases = {}
    allow_member_dimensions = True
    extent_namespaces = {}
    constraint_declarations = {}
    scope_writes = []
    child_stores = {}
    child_constructor_aliases = {}
    current_conditions = {}
    stores = {n.arg: 1 for n in ast.walk(constructor.args) if isinstance(n, ast.arg)}
    parameter_names = frozenset(stores)
    member_stores = {}
    for node in ast.walk(constructor):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            stores[node.id] = stores.get(node.id, 0) + 1
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Store)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("self", *scope_names)
        ):
            member_stores[node.attr] = member_stores.get(node.attr, 0) + 1

    # A record may be forwarded as self.layout while its Field type uses the
    # original local layout. Compare this one-time binding as provenance only;
    # preserve both Host reads and the normal allocation/record validation.
    deleted = {n.id for n in ast.walk(constructor) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Del)}
    deleted_members = {
        n.attr for n in ast.walk(constructor) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Del)
    }
    record_members = {path[0] for path in scope_paths.values() if len(path) == 1}
    for statement in constructor.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target, value = statement.targets[0], statement.value
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and target.attr in record_members
                and member_stores[target.attr] == 1
                and target.attr not in deleted_members
                and isinstance(value, (ast.Name, ast.Attribute))
            ):
                root = value
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and stores.get(root.id) == 1 and root.id not in deleted:
                    source_aliases[target.attr] = statement

    context_reads = _context_dimension_reads(constructor, contexts, operation, stores)
    context_extents = {}

    sparse_axes = set()

    def sparse_dimension(node):
        # Finite static quantities may select an entire physical tree. Do
        # not widen the dimension language for unrelated allocations.
        sparse_axes.update(ast.walk(node))
        return dimension(node)

    def dimension(node, bindings=None, selection_scope=None):
        """Only the already-declared dimension algebra; no model-value evaluation."""
        bindings = bindings or {}
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 2**31 - 1:
            return Extent(("const", node.value))
        if selection_scope is not None and isinstance(node, ast.IfExp):
            guard, invert = layout_guard(selection_scope, node)
            branches = [dimension(branch, bindings, selection_scope) for branch in (node.body, node.orelse)]
            if not all(isinstance(branch, Extent) for branch in branches):
                return None
            for branch in branches:
                namespace_check(selection_scope, branch, node)
            if invert:
                branches.reverse()
            flag = "_forge_package_layout_flag_" + guard
            add(flag, dict(kind="dimension", dtype="i32", layout_guard=guard), node)
            result = Extent(("if_layout", ("dim", flag), *(branch.expression for branch in branches)))
            extent_objects.append(result)
            extent_namespaces[id(result)] = set().union(*(extent_namespaces.get(id(branch), ()) for branch in branches))
            return result
        if isinstance(node, ast.Name):
            if node.id in bindings:
                return bindings[node.id]
            if node in context_reads:
                return context_extents.get(context_reads[node])
            if any(
                current_conditions.get(key) is not value for key, value in alias_conditions.get(node.id, {}).items()
            ):
                fail(module, node, "Dimension alias must remain within its declaration branch")
            choice = shape_aliases.get(node.id) if selection_scope is not None else None
            if node.id in deferred_aliases or choice is not None:
                if node.id in resolving_aliases:
                    return None
                resolving_aliases.add(node.id)
                try:
                    value = dimension(choice if choice is not None else deferred_aliases[node.id], bindings, selection_scope)
                finally:
                    resolving_aliases.remove(node.id)
                if isinstance(value, Extent):
                    alias_checks[node.id] = value.expression
                return value
            if node.id not in aliases and node.id not in stores:
                from taichi_forge.aot._component import _module_final
                from ..sources.constants import locally_bound

                fixed = namespace.get(node.id)
                if (type(fixed) is int and 0 <= fixed <= 2**31 - 1
                        and _module_final(namespace, node.id) and not locally_bound(constructor, node.id)):
                    return Extent(("const", fixed))
            return aliases.get(node.id)
        if isinstance(node, ast.Attribute):
            if not allow_member_dimensions:
                return None
            for scope in scopes:
                name = member(scope, node.attr)
                if declarations.get(name, {}).get("kind") == "dimension" and source_expression(
                    node
                ) == dimension_source(scope, node.attr):
                    # Reading an ordinary integer member is not exporting a
                    # scope's Extent object. Its qualified declaration still
                    # determines the layout; explicit dim() aliases retain
                    # their namespace checks below.
                    if scope_binding(node.value) in scopes:
                        allowed.add(id(node.value))
                    return Extent(("dim", name))
            binding = scope_binding(node.value)
            if isinstance(node.value, ast.Name) and (node.value.id == "self" or binding in scopes):
                name = member(binding, node.attr) if binding in scopes else node.attr
                item = declarations.get(name, (earlier or {}).get(name, {}))
                if (item.get("kind") == "dimension" and not member_stores.get(name)
                        and all(current_conditions.get(key) is value for key, value in item.get("conditions", {}).items())):
                    if binding in scopes:
                        allowed.add(id(node.value))
                    return Extent(("dim", name))
                if (node in sparse_axes and item.get("kind") == "static"
                        and not item.get("kernel_only") and not item.get("conditions")
                        and all(tag == "int" and 0 < value <= 2**31 - 1 for tag, value in item["choices"])):
                    if binding in scopes:
                        allowed.add(id(node.value))
                    return Extent(("dim", name))
                if item.get("kind") == "constant" and "value" in item:
                    from taichi_forge_runtime._static_values import read_static_key

                    value = read_static_key(item["value"])
                    if type(value) is int and 0 <= value <= 2**31 - 1:
                        if scope_binding(node.value) in scopes:
                            allowed.add(id(node.value))
                        return Extent(("const", value))
        if isinstance(node, (ast.Tuple, ast.List)):
            values = tuple(dimension(item, bindings, selection_scope) for item in node.elts)
            return values if all(isinstance(v, Extent) for v in values) else None
        if isinstance(node, ast.Subscript):
            # Project an already proven extent tuple. Never evaluate an owner
            # array or a consumer-selected index while discovering layouts.
            index, sign = node.slice, 1
            if isinstance(index, ast.UnaryOp) and isinstance(index.op, ast.USub):
                index, sign = index.operand, -1
            if isinstance(index, ast.Constant) and type(index.value) is int:
                values = dimension(node.value, bindings, selection_scope)
                offset = sign * index.value
                if isinstance(values, tuple) and -len(values) <= offset < len(values):
                    return values[offset]
            return None
        if isinstance(node, ast.Dict):
            result = {}
            for key, value in zip(node.keys, node.values):
                if not isinstance(key, ast.Constant) or type(key.value) is not str or key.value in result:
                    return None
                extent = dimension(value, bindings, selection_scope)
                if not isinstance(extent, Extent):
                    return None
                result[key.value] = extent
            return result
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "len"
            and "len" not in stores
            and namespace.get("len", len) is len
            and len(node.args) == 1
            and not node.keywords
        ):
            from ..sources.constants import definition_names

            names = definition_names(node.args[0], namespace, constructor)
            if names is not None:
                return Extent(("const", len(names)))
        scope, method = operation(node)
        if method in ("derived_dim", "power_of_two_dim"):
            if (
                len(node.args) != 2
                or node.keywords
                or not isinstance(node.args[0], ast.Constant)
                or type(node.args[0].value) is not str
                or not node.args[0].value.isidentifier()
                or node.lineno < scopes[scope].lineno
            ):
                fail(module, node, "Derived dimensions require a literal name and declared expression")
            local_name = node.args[0].value
            name = member(scope, local_name)
            value = dimension(node.args[1], bindings, scope)
            if not isinstance(value, Extent) or not extent_dependencies(value.expression):
                fail(module, node, "Derived dimension requires the existing declared dimension algebra")
            expression = value.expression
            namespace_check(scope, value, node)
            if method == "power_of_two_dim":
                expression = ("ceil_pow2", expression)

            # Dependencies are declared in source order. Check the new edge
            # against existing relations; do not infer an independent count.
            def check(key, visiting):
                if key in visiting:
                    fail(module, node, f"Cyclic derived dimension {key!r}")
                declaration = declarations.get(key, {})
                if declaration.get("kind") != "dimension":
                    fail(module, node, f"Undeclared dimension {key!r}")
                for child in extent_dependencies(declaration.get("expression", ("const", 0))):
                    check(child, (*visiting, key))

            for dependency in extent_dependencies(expression):
                check(dependency, (name,))
            allowed.add(id(node.func.value))
            add(
                name,
                member_spec(
                    scope,
                    local_name,
                    kind="dimension",
                    dtype="i32",
                    expression=expression,
                    **({"conditions": dict(current_conditions)} if current_conditions else {}),
                    scope_allocation=origin(scope),
                ),
                node,
            )
            return scoped_extent(scope, name)
        if method == "sequence_dim":
            if (scope_paths[scope] or len(node.args) != 3 or len(node.keywords) != 1
                    or node.keywords[0].arg != "reduction"
                    or not isinstance(node.keywords[0].value, ast.Constant)
                    or node.keywords[0].value.value not in ("sum", "uniform")
                    or any(not isinstance(arg, ast.Constant) or type(arg.value) is not str
                           or not arg.value.isidentifier() for arg in node.args)):
                fail(module, node, "sequence_dim requires literal names and a sum or uniform reduction")
            name, sequence, source = (arg.value for arg in node.args)
            sequence_item = declarations.get(sequence, (earlier or {}).get(sequence, {}))
            if sequence_item.get("kind") != "host_owner_sequence" or sequence_item.get("conditions"):
                fail(module, node, "sequence_dim requires a declared unconditional owner sequence")
            relation = dict(sequence=sequence, member=source, reduction=node.keywords[0].value.value)
            previous = declarations.get(name, {}).get("sequence_dimension")
            if previous is not None and previous != relation:
                fail(module, node, f"Conflicting owner sequence dimension {name!r}")
            add(name, dict(kind="dimension", dtype="i32", scope_allocation=origin(scope)), node)
            declarations[name]["sequence_dimension"] = relation
            allowed.add(id(node.func.value))
            return scoped_extent(scope, name)
        if method == "owner_dim":
            if (
                scope_paths[scope]
                or len(node.args) != 2
                or node.keywords
                or any(
                    not isinstance(arg, ast.Constant) or type(arg.value) is not str or not arg.value.isidentifier()
                    for arg in node.args
                )
            ):
                fail(module, node, "owner_dim requires a declared owner reference and a literal dimension name")
            reference, name = (arg.value for arg in node.args)
            source = declarations.get(reference, (earlier or {}).get(reference, {}))
            if source.get("kind") != "owner_input" or source.get("conditions"):
                fail(module, node, "owner_dim requires an unconditional declared owner reference")
            identity = _capture_id((reference, name))
            add(
                identity,
                dict(
                    kind="dimension",
                    dtype="i32",
                    path=[reference, name],
                    owner_dimension=[reference, name],
                    scope_allocation=origin(scope),
                ),
                node,
            )
            allowed.add(id(node.func.value))
            return scoped_extent(scope, identity)
        if method in ("dim", "parent_dim"):
            name = (
                (
                    node.args[0].value
                    if isinstance(node.args[0], ast.Constant)
                    else bindings.get(node.args[0].id) if isinstance(node.args[0], ast.Name) else None
                )
                if len(node.args) == 1
                else None
            )
            if len(node.args) != 1 or not isinstance(name, str) or not name.isidentifier():
                fail(module, node, "ResourceScope.dim requires a literal owner attribute name")
            if node.keywords:
                if (method != "dim" or len(node.keywords) != 1 or node.keywords[0].arg != "affects_plan"
                        or not isinstance(node.keywords[0].value, ast.Constant)
                        or type(node.keywords[0].value.value) is not bool):
                    fail(module, node, "ResourceScope.dim affects_plan requires a literal bool")
                # The Host records the plan after binding this ordinary count.
                node._package_plan_extent = True
            if node.lineno < scopes[scope].lineno:
                fail(module, node, "Dimension declaration precedes its resource scope")
            allowed.add(id(node.func.value))
            path = scope_paths[scope]
            if method == "parent_dim":
                if not path:
                    fail(module, node, "parent_dim requires a declared record scope")
                path = path[:-1]
            identity = _capture_id((*path, name))
            add(
                identity,
                dict(
                    kind="dimension",
                    dtype="i32",
                    scope_allocation=origin(scope),
                    **({"path": list((*path, name))} if path else {}),
                    **({"affects_plan": True} if node.keywords and node.keywords[0].value.value else {}),
                ),
                node,
            )
            return scoped_extent(scope, identity)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "tuple"
            and node.func.id not in stores
            and namespace.get("tuple", tuple) is tuple
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.GeneratorExp)
        ):
            generator = node.args[0]
            if len(generator.generators) != 1:
                return None
            loop = generator.generators[0]
            if (
                not isinstance(loop.target, ast.Name)
                or loop.ifs
                or loop.is_async
                or not isinstance(loop.iter, (ast.Tuple, ast.List))
                or not all(isinstance(item, ast.Constant) and type(item.value) is str for item in loop.iter.elts)
            ):
                return None
            values = tuple(
                dimension(generator.elt, {**bindings, loop.target.id: item.value}, selection_scope) for item in loop.iter.elts
            )
            return values if all(isinstance(item, Extent) for item in values) else None
        if isinstance(node, ast.BinOp):
            methods = {ast.Add: "__add__", ast.Sub: "__sub__", ast.Mult: "__mul__", ast.FloorDiv: "__floordiv__"}
            method = methods.get(type(node.op))
            left, right = dimension(node.left, bindings, selection_scope), dimension(node.right, bindings, selection_scope)
            if isinstance(left, tuple) or isinstance(right, tuple):
                # Model dimensions remain symbolic. Only a known index rank
                # may expand here, including when evaluating an unrelated Host
                # assignment that happens to repeat a sequence many times.
                from taichi_forge._lib import core

                if isinstance(node.op, ast.Add) and isinstance(left, tuple) and isinstance(right, tuple):
                    if len(left) + len(right) <= core.get_max_num_indices():
                        return left + right
                if isinstance(node.op, ast.Mult):
                    axes, count = (left, right) if isinstance(left, tuple) else (right, left)
                    if isinstance(count, Extent) and count.expression[0] == "const":
                        repeats = count.expression[1]
                        if len(axes) * repeats <= core.get_max_num_indices():
                            return axes * repeats
                return None
            if method is not None and isinstance(left, Extent) and isinstance(right, Extent):
                result = getattr(left, method)(right)
                extent_objects.append(result)
                extent_namespaces[id(result)] = extent_namespaces.get(id(left), set()) | extent_namespaces.get(
                    id(right), set()
                )
                return result
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "exp2" and not node.args and not node.keywords):
            exponent = dimension(node.func.value, bindings, selection_scope)
            if isinstance(exponent, Extent):
                node._package_plan_extent = True
                result = exponent.exp2()
                extent_objects.append(result)
                extent_namespaces[id(result)] = extent_namespaces.get(id(exponent), set())
                return result
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("maximum", "minimum")
            and len(node.args) == 1
            and not node.keywords
        ):
            left, right = dimension(node.func.value, bindings, selection_scope), dimension(node.args[0], bindings, selection_scope)
            if isinstance(left, Extent) and isinstance(right, Extent):
                result = getattr(left, node.func.attr)(right)
                extent_objects.append(result)
                extent_namespaces[id(result)] = extent_namespaces.get(id(left), set()) | extent_namespaces.get(
                    id(right), set()
                )
                return result
        if isinstance(node, ast.Call):
            from .extent_helpers import project_extent_helper

            return project_extent_helper(node, namespace, dimension, shadowed=stores)
        return None

    def scoped_extent(scope, name):
        result = Extent(("dim", name))
        # Hold the Extent too: temporary-expression IDs cannot be reused.
        extent_objects.append(result)
        extent_namespaces[id(result)] = {scope_paths[scope]}
        return result

    extent_objects = []

    def namespace_check(scope, value, node):
        for extent in value if isinstance(value, tuple) else (value,):
            if extent_namespaces.get(id(extent), set()) - {scope_paths[scope]}:
                fail(
                    module,
                    node,
                    "Dimension expressions cannot escape their ResourceScope record namespace; use parent_dim",
                )

    parameters = (*constructor.args.posonlyargs, *constructor.args.args, *constructor.args.kwonlyargs)
    # Scoped existing-owner assignments need an explicit source type. Scalar
    # assignments still acquire their role from dim/value/static declarations.
    from ..sources.factories import _source_value
    import inspect

    typed_owner_parameters = set()
    typed_owner_types = {}
    prepared_owner_domains = {}
    from ..owners.input_families import owner_annotation_types

    from ..owners.input_families import local_owner_annotations

    local_owner_types = local_owner_annotations(constructor, namespace, stores, deleted)
    for parameter in parameters:
        choices = owner_annotation_types(parameter.annotation, namespace)
        if choices:
            typed_owner_parameters.add(parameter.arg)
            if len(choices) == 1:
                declared = choices[0]
                typed_owner_types[parameter.arg] = declared.__module__ + "." + declared.__qualname__
            elif getattr(constructor, "_package_preparation_method", False):
                prepared_owner_domains[parameter.arg] = tuple(
                    cls.__module__ + "." + cls.__qualname__ for cls in choices
                )
    defaults = (
        dict(
            zip(
                [arg.arg for arg in (*constructor.args.posonlyargs, *constructor.args.args)][
                    -len(constructor.args.defaults) :
                ],
                constructor.args.defaults,
            )
        )
        if constructor.args.defaults
        else {}
    )
    defaults.update(zip((arg.arg for arg in constructor.args.kwonlyargs), constructor.args.kw_defaults))
    boolean_parameters = {
        arg.arg
        for arg in parameters
        if stores.get(arg.arg) == 1
        and (
            isinstance(defaults.get(arg.arg), ast.Constant)
            and type(defaults[arg.arg].value) is bool
            or isinstance(arg.annotation, ast.Name)
            and arg.annotation.id == "bool"
            and namespace.get("bool", bool) is bool
        )
    }
    optional_records = set()
    optional_members = set()
    record_group_conditions = {}

    def absent_record(call):
        if not (
            operation(call)[1] in ("record", "owner_reference")
            and len(call.args) == 2
            and isinstance(call.args[0], ast.Constant)
            and type(call.args[0].value) is str
            and call.args[0].value.isidentifier()
            and isinstance(call.args[1], ast.Constant)
            and call.args[1].value is None
            and len(call.keywords) == 1
            and call.keywords[0].arg == "optional"
            and isinstance(call.keywords[0].value, ast.Constant)
            and call.keywords[0].value.value is True
        ):
            return None
        return call.args[0].value

    def owner_source(call):
        # Resolve forwarded aliases for proof only. The Host still evaluates
        # each original argument exactly once, in the caller's order.
        return expand_local_type(call.args[1], {}, kind) if len(call.args) == 2 else None

    def optional_arm(body):
        fields, records, borrows = set(), {}, set()
        owners = set()

        def declared_owner_path(reference, *, local_only=False):
            # Recognize aliases of declared owners, including one introduced
            # earlier in this arm. Normal declaration/type checks still follow.
            path = []
            while isinstance(reference, ast.Attribute):
                path.insert(0, reference.attr)
                reference = reference.value
            return (
                path and isinstance(reference, ast.Name) and reference.id == "self"
                and (path[0] in owners or (
                    not local_only and {**(earlier or {}), **declarations}.get(path[0], {}).get("kind")
                    in ("owner", "owner_input")))
            )

        for node in body:
            if isinstance(node, ast.If):
                left, right = optional_arm(node.body), optional_arm(node.orelse)
                # A nested type choice is present only when every arm provides
                # the same resources. Normal statement analysis still proves
                # its guards and checks mutually exclusive owner constructors.
                if (left is None or right is None or left != right or left[1]):
                    return None
                fields.update(left[0])
                borrows.update(left[2])
                continue
            call = node.value if isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)) else None
            scope, method = operation(call)
            if method in ("field", "vector_field", "matrix_field"):
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else [node.target] if isinstance(node, ast.AnnAssign) else []
                )
                if (
                    len(targets) != 1
                    or not isinstance(targets[0], ast.Attribute)
                    or not isinstance(targets[0].value, ast.Name)
                    or not (targets[0].value.id == "self" or scope_binding(targets[0].value) in scopes)
                ):
                    return None
                fields.add(targets[0].attr)
            elif method == "record" or method == "owner_reference" and absent_record(call) is not None:
                name = absent_record(call)
                if not isinstance(node, ast.Expr) or name is None or name in records:
                    return None
                records[name] = call
            elif method == "borrow" and isinstance(node, ast.Expr):
                if len(call.args) != 2 or not isinstance(call.args[0], ast.Constant):
                    return None
                fields.add(call.args[0].value)
                borrows.add(call.args[0].value)
            elif method == "owner_reference" and isinstance(node, ast.Expr):
                source = owner_source(call)
                if (len(call.args) != 2 or call.keywords
                        or not isinstance(call.args[0], ast.Constant)
                        or not (isinstance(source, ast.Name)
                                and (source.id in typed_owner_parameters
                                     or source.id in local_owner_types
                                     and local_owner_types[source.id][0] < call.lineno)
                                or declared_owner_path(source))):
                    return None
                fields.add(call.args[0].value)
                if declared_owner_path(source, local_only=True):
                    # This alias cannot outlive the owner declared by the same
                    # arm. External inputs still require their own absence arm.
                    borrows.add(call.args[0].value)
                owners.add(call.args[0].value)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(call, ast.Name):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if (len(targets) == 1 and isinstance(targets[0], ast.Attribute)
                        and scope_binding(targets[0].value) in scopes
                        and call.id in typed_owner_parameters and stores[call.id] == 1
                        and call.id not in deleted):
                    fields.add(targets[0].attr)
                    owners.add(targets[0].attr)
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(call, ast.Call):
                target = node.targets[0]
                if isinstance(target, ast.Attribute) and scope_binding(target.value) in scopes:
                    from ..sources.factories import _source_value
                    import inspect

                    if inspect.isclass(_source_value(call.func, namespace)):
                        fields.add(target.attr)
                        owners.add(target.attr)
        return fields, records, borrows

    def paired_records(statement):
        arms = [optional_arm(statement.body), optional_arm(statement.orelse)]
        if any(arm is None for arm in arms):
            return None
        (left, absent_left, borrowed_left), (right, absent_right, borrowed_right) = arms
        # A source alias follows its guarded allocation; it need not invent a
        # second absent record when the owning child already has one. Explicit
        # absence declarations must still name a resource in the opposite arm.
        if (
            not (left or right)
            or left - borrowed_left != absent_right.keys() - borrowed_left
            or right - borrowed_right != absent_left.keys() - borrowed_right
            or not absent_right.keys() <= left
            or not absent_left.keys() <= right
            or left & right
        ):
            return None
        return [*absent_left.values(), *absent_right.values()]

    def presence_parameter(statement, parameter, *, nonnull=False):
        calls = paired_records(statement)
        if not calls:
            return None
        name = (
            "_forge_package_presence_"
            + hashlib.sha256(f"{module}:{constructor.lineno}:{parameter}".encode()).hexdigest()
        )
        scope, _ = operation(calls[0])
        binding = constructor.name != "__init__" and nonnull and parameter in typed_owner_parameters
        if binding:
            # Both arms must bind the same port. Its actual value then supplies
            # presence even when the method is called again with a new owner.
            present, absent = (statement.body, statement.orelse) if isinstance(
                statement.test.ops[0], ast.IsNot) else (statement.orelse, statement.body)
            if (len(present) != 1 or len(absent) != 1 or len(calls) != 1
                    or not isinstance(present[0], ast.Expr) or not isinstance(present[0].value, ast.Call)):
                return None
            ref = present[0].value
            source = owner_source(ref)
            if (operation(ref) != (scope, "owner_reference")
                    or not isinstance(source, ast.Name) or source.id != parameter):
                return None
            statement._package_bound_owner_presence = (name, parameter)
        if name not in declarations:
            add(
                name,
                dict(
                    kind="static",
                    choices=[("bool", False), ("bool", True)],
                    kernel_only=False,
                    **({"prepared_presence": True} if binding else {
                        "presence_parameter": parameter, **({"presence_nonnull": True} if nonnull else {})
                    }),
                    scope_allocation=origin(scope),
                ),
                statement,
            )
        optional_records.update(id(call) for call in calls)
        return name

    def layout_guard(scope, choice):
        # Scope escape checks below use the original Name's identity.
        # Expansion deep-copies that node. Only forwarded helper arguments
        # need substitution in a literal owner or record layout predicate.
        test, invert = choice.test, False
        if any(hasattr(part, "_package_forwarded_argument") for part in ast.walk(test)):
            test = expand_local_type(test, {}, kind)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            test, invert = test.operand, True
        identity = None
        if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name):
            binding = scope_binding(test.value)
            if binding in scopes:
                identity = member(binding, test.attr)
                allowed.add(id(test.value))
            elif test.value.id == "self":
                identity = test.attr
        declaration = declarations.get(identity, (earlier or {}).get(identity, {}))
        if not (
            declaration.get("kind") == "static"
            and {tuple(value) for value in declaration["choices"]} == {("bool", False), ("bool", True)}
            and not declaration.get("kernel_only")
            and all(current_conditions.get(key) is value for key, value in declaration.get("conditions", {}).items())
        ):
            fail(module, choice, "Field shape selection requires a declared boolean static on this branch")
        return identity, invert

    def declared_shape(scope, shape_node):
        """Resolve one existing static layout choice before materialization."""
        shape = dimension(shape_node)
        policy = None
        choice = shape_node
        visited_shapes = set()
        while isinstance(choice, ast.Name) and choice.id in shape_aliases and choice.id not in visited_shapes:
            visited_shapes.add(choice.id)
            choice = shape_aliases[choice.id]
        if shape is None and isinstance(choice, ast.IfExp):
            identity, invert = layout_guard(scope, choice)
            branches = [dimension(branch) for branch in (choice.body, choice.orelse)]
            branches = [(branch,) if isinstance(branch, Extent) else branch for branch in branches]
            if any(not isinstance(branch, tuple) for branch in branches):
                fail(module, choice, "Field shape alternatives require declared dimensions and their algebra")
            if invert:
                branches.reverse()
            policy = dict(condition=identity, if_true=branches[0], if_false=branches[1])
            shape = branches[1]
            for branch in branches:
                namespace_check(scope, branch, shape_node)
        namespace_check(scope, shape, shape_node)
        return (shape,) if isinstance(shape, Extent) else shape, policy

    def declared_dtype(scope, dtype, *, allow_choice):
        """Use the same finite scalar type choice for storage and borrowed ports."""
        choice = dtype
        visited = set()
        while isinstance(choice, ast.Name) and choice.id in shape_aliases and choice.id not in visited:
            visited.add(choice.id)
            choice = shape_aliases[choice.id]
        if not isinstance(choice, ast.IfExp):
            return dtype, None
        test, invert = choice.test, False
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            test, invert = test.operand, True
        identity = None
        if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name):
            binding = scope_binding(test.value)
            if binding in scopes:
                identity = member(binding, test.attr)
                allowed.add(id(test.value))
            elif test.value.id == "self":
                identity = test.attr
        declaration = declarations.get(identity, (earlier or {}).get(identity, {}))
        if not (
            allow_choice
            and declaration.get("kind") == "static"
            and {tuple(value) for value in declaration["choices"]} == {("bool", False), ("bool", True)}
            and not declaration.get("kernel_only")
            and all(current_conditions.get(key) is value
                    for key, value in declaration.get("conditions", {}).items())
        ):
            fail(module, choice, "Field dtype selection requires a declared boolean static on this branch")
        branches = [choice.body, choice.orelse]
        if invert:
            branches.reverse()
        return branches[1], dict(condition=identity, if_true=branches[0], if_false=branches[1])

    input_guards = {}

    def declare_static(scope, call, statement, conditions=None, *, prepass=False):
        from taichi_forge.aot._component import StaticValue, _static_value

        def domain_value(expression):
            try:
                return ast.literal_eval(expression)
            except (TypeError, ValueError):
                from ..sources.types import expand_local_type
                from taichi_forge_runtime._static_values import read_static_key

                expression = expand_local_type(expression, {}, kind)
                if isinstance(expression, (ast.Tuple, ast.List)):
                    return tuple(domain_value(item) for item in expression.elts)
                if (
                    isinstance(expression, ast.Attribute)
                    and isinstance(expression.value, ast.Name)
                    and expression.value.id == "self"
                ):
                    constant = declarations.get(expression.attr, (earlier or {}).get(expression.attr, {}))
                    if constant.get("kind") == "constant" and "value" in constant:
                        return read_static_key(constant["value"])
                raise ValueError("Static choices require literal values or declared definition constants") from None

        if (
            len(call.args) != 1
            or not isinstance(call.args[0], ast.Constant)
            or type(call.args[0].value) is not str
            or not call.args[0].value.isidentifier()
            or statement.lineno < scopes[scope].lineno
        ):
            fail(module, call, "Static declaration requires one literal owner attribute name")
        keywords = {k.arg: k.value for k in call.keywords}
        if (
            len(keywords) != len(call.keywords)
            or "choices" not in keywords
            or set(keywords) - {"choices", "kernel_only"}
        ):
            fail(module, call, "Static declaration requires explicit finite choices")
        excluded_pairs = None
        excluded_groups = None
        try:
            dtype_domain = call.func.attr == "static_dtype"
            if dtype_domain:
                from ..sources.types import expand_local_type
                from ..sources.factories import _source_value
                from taichi_forge.types import primitive_types

                nodes = keywords["choices"]
                if not isinstance(nodes, (ast.Tuple, ast.List)):
                    raise ValueError("static_dtype requires explicit primitive type choices")
                choices = tuple(_source_value(expand_local_type(node, {}, kind), namespace) for node in nodes.elts)
                if any(
                    id(value) not in primitive_types.type_ids or value is int or value is float or value is bool
                    for value in choices
                ):
                    raise ValueError("static_dtype choices must be primitive DSL types")
            elif isinstance(keywords["choices"], ast.IfExp):
                from ..sources.types import expand_local_type

                # The normal Host declaration checks the selected arm when it
                # binds an instance. Only a declared owner boolean can relate
                # two finite axes without executing application preparation.
                expr = keywords["choices"]
                # Resolve forwarded owner arguments just as for an ordinary
                # declaration guard. Keep the original Host expression intact.
                test = expand_local_type(expr.test, {}, kind)
                invert = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
                if invert:
                    test = test.operand
                test = _choice_predicate(test, constructor, namespace, declarations, earlier)
                conjunction = isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)
                operands = test.values if isinstance(test, ast.BoolOp) else (test,)
                guards = {}
                # Python reaches the next operand only after every earlier
                # operand was true for 'and', or false for 'or'.
                reached = {}
                guarded = set()
                for guard in operands:
                    negative = isinstance(guard, ast.UnaryOp) and isinstance(guard.op, ast.Not)
                    if negative:
                        guard = guard.operand
                    path = []
                    while isinstance(guard, ast.Attribute):
                        path.append(guard.attr)
                        guard = guard.value
                    if (scope_paths[scope] or not path or not isinstance(guard, ast.Name)
                            or guard.id != "self" or path[-1] == call.args[0].value):
                        raise ValueError("Conditional choices require a declared owner boolean")
                    name = ".".join(reversed(path))
                    if len(path) == 1:
                        prior = declarations.get(name, (earlier or {}).get(name, {}))
                        # Conditional declarations are visited in source
                        # order by the complete pass below.
                        pending = prepass and not prior and bool(reached)
                        if not pending and (prior.get("kind") != "static"
                                or any(reached.get(n) is not v for n, v in prior.get("conditions", {}).items())
                                or any(tag != "bool" for tag, _ in prior["choices"])):
                            raise ValueError("Conditional choices require a present boolean declaration")
                        if pending or prior.get("conditions"):
                            guarded.add(path[0])
                    else:
                        # Keep the evaluation prefix until owner input types
                        # and their member presence conditions are known.
                        input_guards[path[-1]] = call
                        guarded.add(name)
                    guards[name, negative] = None
                    reached[name] = conjunction != negative
                arms = [domain_value(arm) for arm in (expr.orelse, expr.body)]
                if not all(isinstance(arm, (list, tuple)) and arm and all(type(v) is bool for v in arm)
                           and len(set(arm)) == len(arm) for arm in arms):
                    raise ValueError("Conditional choices require distinct boolean literals in each arm")
                if any("." in name for name, _ in guards) and set(arms[0]) == set(arms[1]):
                    raise ValueError("Conditional choices on input paths require distinct domains")
                choices = tuple(dict.fromkeys((*arms[0], *arms[1])))
                # The all-true conjunction (or all-false disjunction) needs
                # one joint proof. Each opposite literal proves the other arm.
                # Keep signs attached to the original axes through qualification.
                names = tuple(name for name, _ in guards)
                excluded_pairs, excluded_groups = [], []
                for flag, arm in zip((invert, not invert), arms):
                    for value in choices:
                        if value in arm:
                            continue
                        required = tuple(flag != negative for _, negative in guards)
                        if len(names) > 1 and flag == conjunction:
                            when = required[0] if len(set(required)) == 1 else required
                            excluded_groups.append((names, when, value))
                        else:
                            for index, (name, when) in enumerate(zip(names, required)):
                                if index and name in guarded:
                                    prefix = tuple(not v for v in required[:index])
                                    excluded_groups.append((names[:index + 1], (*prefix, when), value))
                                else:
                                    excluded_pairs.append((name, when, value))
            else:
                choices = domain_value(keywords["choices"])
            kernel_only = ast.literal_eval(keywords.get("kernel_only", ast.Constant(False)))
            if not isinstance(choices, (tuple, list)):
                raise ValueError("choices must be a tuple or list")
            declaration = StaticValue(choices=choices, kernel_only=kernel_only)
        except (TypeError, ValueError) as error:
            if call.func.attr == "static_dtype":
                fail(module, call, f"Invalid static dtype domain: {error}")
            choices = keywords["choices"]
            name = call.args[0].value
            # An existing singleton type declaration can describe the model's
            # tensor extent. Require identical declared provenance and later
            # prove a tensor-axis use; arbitrary computed static domains fail.
            if not (
                isinstance(choices, (ast.Tuple, ast.List))
                and len(choices.elts) == 1
                and source_expression(choices.elts[0]) == dimension_source(scope, name)
                and isinstance(keywords.get("kernel_only", ast.Constant(False)), ast.Constant)
                and keywords.get("kernel_only", ast.Constant(False)).value is False
            ):
                fail(module, call, f"Static domain for {name!r} must contain distinct immutable literal choices: {error}")
            identity = member(scope, name)
            model_candidates[identity] = call
            allowed.add(id(call.func.value))
            add(
                identity,
                member_spec(scope, name, kind="dimension", dtype="i32", scope_allocation=origin(scope)),
                statement,
            )
            return
        allowed.add(id(call.func.value))
        add(
            member(scope, call.args[0].value),
            member_spec(
                scope,
                call.args[0].value,
                kind="static",
                choices=[_static_value(v) for v in declaration.choices],
                **({"excluded_static_pairs": excluded_pairs} if excluded_pairs else {}),
                **({"excluded_static_groups": excluded_groups} if excluded_groups else {}),
                kernel_only=kernel_only,
                **({"static_dtype": True} if dtype_domain else {}),
                static_declaration=[statement.lineno, statement.col_offset],
                **({"conditions": dict(conditions)} if conditions else {}),
                scope_allocation=origin(scope),
            ),
            statement,
        )

    def statements(body, conditions=None):
        conditions = conditions or {}
        for statement in body:
            if id(statement) in contexts:
                context_scope = contexts[id(statement)]
                group = scope_groups[context_scope]
                group_conditions = {**conditions, **record_group_conditions.get(context_scope, {})}
                builders[group]["conditions"] = group_conditions
                yield from statements(statement.body, group_conditions)
            elif isinstance(statement, ast.If) and any(
                operation(n)[0]
                or isinstance(n, ast.Attribute)
                and isinstance(n.ctx, ast.Store)
                and scope_binding(n.value) in scopes
                for n in ast.walk(statement)
            ):
                if (
                    isinstance(statement.test, ast.BoolOp)
                    and isinstance(statement.test.op, ast.And)
                    and not statement.orelse
                ):
                    # Read a positive conjunction as nested guards. The emitted
                    # Host condition remains untouched, including short-circuiting.
                    nested = statement.body
                    for term in reversed(statement.test.values):
                        nested = [ast.copy_location(ast.If(term, nested, []), statement)]
                    yield from statements(nested, conditions)
                    continue
                # An optional plain record already has an existing Component
                # presence contract. Its leaf declarations describe the present
                # branch; they do not create a second boolean configuration axis.
                test = statement.test
                if (
                    isinstance(test, ast.Compare)
                    and len(test.ops) == 1
                    and isinstance(test.ops[0], (ast.Is, ast.IsNot))
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value is None
                ):
                    record_scope = None
                    for key in scopes:
                        path = scope_paths[key]
                        if (
                            path
                            and declarations.get(_capture_id(path), {}).get("optional")
                            and source_expression(test.left) == source_expression(scopes[key].value.args[1])
                        ):
                            source = scopes[key].value.args[1]
                            while isinstance(source, ast.Attribute):
                                source = source.value
                            if not isinstance(source, ast.Name) or stores.get(source.id) != 1 or source.id in deleted:
                                fail(module, test, "Optional record guard requires an unchanged source binding")
                            record_scope = key
                            break
                    if record_scope is not None:
                        present, absent = (
                            (statement.body, statement.orelse)
                            if isinstance(test.ops[0], ast.IsNot)
                            else (statement.orelse, statement.body)
                        )
                        path = scope_paths[record_scope]
                        guarded_groups = {
                            contexts[id(part)] for item in present for part in ast.walk(item) if id(part) in contexts
                        }
                        for branch, is_present in ((present, True), (absent, False)):
                            for part in (n for item in branch for n in ast.walk(item)):
                                nested_scope, method = operation(part)
                                if nested_scope is not None and (
                                    not is_present
                                    or not (
                                        scope_paths[nested_scope][: len(path)] == path
                                        and method
                                        in (
                                            "dim",
                                            "parent_dim",
                                            "value",
                                            "static",
                                            "static_dtype",
                                            "require_le",
                                            "borrow",
                                        )
                                        or nested_scope in guarded_groups
                                        and method in ("dim", "field", "vector_field", "matrix_field", "struct_field")
                                    )
                                ):
                                    fail(
                                        module,
                                        part,
                                        "Optional record guard may only declare its present members or explicit workspace groups",
                                    )
                        for group in guarded_groups:
                            record_group_conditions.setdefault(group, {})[_capture_id(path)] = True
                        yield from statements(present, conditions)
                        continue
                    if getattr(constructor, "_package_preparation_method", False):
                        from collections import ChainMap
                        from .borrows import needs_source_proof

                        present, absent = (
                            (statement.body, statement.orelse)
                            if isinstance(test.ops[0], ast.IsNot)
                            else (statement.orelse, statement.body)
                        )
                        calls = [part.value for part in present if isinstance(part, ast.Expr)]
                        borrows = [call for call in calls if operation(call)[1] == "borrow"]
                        triggers = {
                            (operation(call)[0], call.args[0].value)
                            for call in borrows
                            if call.args and isinstance(call.args[0], ast.Constant) and type(call.args[0].value) is str
                        }

                        def associated_constraint(call):
                            scope, method = operation(call)
                            when = next((k.value for k in call.keywords if k.arg == "when"), None)
                            return (
                                method == "require_le"
                                and isinstance(when, ast.Constant)
                                and (scope, when.value) in triggers
                            )

                        if (
                            borrows
                            and needs_source_proof(test.left, ChainMap(declarations, earlier or {}))
                            and len(calls) == len(present)
                            and all(isinstance(part, ast.Pass) for part in absent)
                            and all(
                                isinstance(call, ast.Call) and (call in borrows or associated_constraint(call))
                                for call in calls
                            )
                            and all(
                                len(call.args) == 2 and source_expression(call.args[1]) == source_expression(test.left)
                                for call in borrows
                            )
                        ):
                            # This is the existing optional Field contract, not
                            # a model configuration axis. Project absence through
                            # the same borrow binding; keep dimension expressions
                            # in the present arm so they are not evaluated on None.
                            statement._package_optional_input_borrows = borrows
                            for call in borrows:
                                call._package_optional_borrow = True
                            yield from statements(present, conditions)
                            continue
                # Shared declaration helpers retain a one-evaluation Host alias
                # for their owner argument. Admission follows its proven source,
                # while emitted Host code keeps the alias and original condition.
                from ..sources.types import expand_local_type

                test, expected = expand_local_type(statement.test, {}, kind), True
                if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                    test, expected = test.operand, False
                name = (
                    test.attr
                    if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name) and test.value.id == "self"
                    else None
                )
                if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name):
                    binding = scope_binding(test.value)
                    if binding in scopes:
                        name = member(binding, test.attr)
                if isinstance(test, ast.Name) and test.id in boolean_parameters:
                    name = presence_parameter(statement, test.id)
                elif (
                    isinstance(test, ast.Compare)
                    and len(test.ops) == 1
                    and isinstance(test.ops[0], (ast.Is, ast.IsNot))
                    and isinstance(test.left, ast.Name)
                    and test.left.id in parameter_names
                    and stores[test.left.id] == 1
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value is None
                ):
                    name = presence_parameter(statement, test.left.id, nonnull=True)
                    expected = isinstance(test.ops[0], ast.IsNot) == expected
                declaration = declarations.get(name, (earlier or {}).get(name, {}))
                if declaration.get("kind") == "constant" and declaration.get("value", (None,))[0] == "bool":
                    selected = declaration["value"][1] == expected
                    inactive = statement.orelse if selected else statement.body
                    # The original Host condition stays in source. Only the
                    # fixed class layout's live declarations enter this owner.
                    for branch in inactive:
                        allowed.update(id(n) for n in ast.walk(branch) if scope_binding(n) in scopes)
                    yield from statements(statement.body if selected else statement.orelse, conditions)
                    continue
                if not (
                    declaration.get("kind") == "static"
                    and bool(declaration["choices"])
                    and {tuple(v) for v in declaration["choices"]} <= {("bool", False), ("bool", True)}
                    and not declaration["kernel_only"]
                    and name not in conditions
                    and all(conditions.get(key) is value for key, value in declaration.get("conditions", {}).items())
                ):
                    fail(
                        module,
                        statement,
                        "Conditional resources require an unconditional declared boolean owner static",
                    )
                calls = paired_records(statement)
                if calls is not None:
                    optional_records.update(id(call) for call in calls)
                yield from statements(statement.body, {**conditions, name: expected})
                yield from statements(statement.orelse, {**conditions, name: not expected})
            else:
                yield statement, conditions

    def unconditional_statements(body):
        for statement in body:
            if id(statement) in contexts:
                yield from unconditional_statements(statement.body)
            else:
                yield statement

    def declare_constant(scope, call, statement):
        if initial_conditions:
            fail(module, call, "Definition constants must remain unconditional")
        if (
            scope_paths[scope]
            or len(call.args) != 1
            or call.keywords
            or not isinstance(call.args[0], ast.Constant)
            or type(call.args[0].value) is not str
            or not call.args[0].value.isidentifier()
            or statement.lineno < scopes[scope].lineno
        ):
            fail(module, call, "Constant declaration requires one literal owner attribute name")
        allowed.add(id(call.func.value))
        add(
            call.args[0].value,
            dict(
                kind="constant",
                constant_declaration=[statement.lineno, statement.col_offset],
                scope_allocation=origin(scope),
            ),
            statement,
        )

    # A declaration describes the legal domain, independent of when Host Python
    # performs its check. Actual attribute values remain checked at allocation.
    for statement in unconditional_statements(constructor.body):
        if isinstance(statement, ast.Expr):
            scope, method = operation(statement.value)
            if method == "constant":
                declare_constant(scope, statement.value, statement)
    if owner_node is not None:
        from ..sources.constants import resolve_constants

        resolve_constants(
            module, owner_node, declarations, namespace, fail, constructor=constructor, owner_class=owner_class
        )

    def finish(result):
        # These recursive visitors share the constructor, its ASTs and all
        # preceding fields. Release that work as soon as the facts are returned.
        nonlocal dimension, optional_arm, statements, unconditional_statements, source_expression
        dimension = optional_arm = statements = unconditional_statements = source_expression = None
        return result

    if declaration_constants_only:
        # Preparation-domain discovery needs the parent's fixed definitions
        # before its full schema can use the preparation's boolean domains.
        # This projection does not admit resources or execute either Host path.
        return finish({name: item for name, item in declarations.items() if item["kind"] == "constant"})

    for statement in unconditional_statements(constructor.body):
        if isinstance(statement, ast.Expr):
            scope, method = operation(statement.value)
            if method in ("static", "static_dtype"):
                declare_static(scope, statement.value, statement, initial_conditions, prepass=True)

    if declaration_domains_only:
        # A discovery input, not an admitted schema. The complete owner and
        # preparation passes must still validate every allocation and use.
        return finish({name: item for name, item in declarations.items() if item["kind"] == "static"})

    from .native_storage import owner_member, placement_matches, read_node

    storage_nodes = {}
    conditional_fields = set()
    for statement, conditions in statements(constructor.body, initial_conditions):
        current_conditions = conditions
        call = statement.value if isinstance(statement, (ast.Expr, ast.Assign, ast.AnnAssign)) else None
        scope, method = operation(call)
        native_node = read_node(statement, storage_nodes, sparse_dimension, lambda value: qualified_kind(value, kind),
                                lambda node, message: fail(module, node, message))
        if native_node is not None:
            if conditions or member_stores[native_node] != 1:
                fail(module, statement, "Sparse SNode placement requires an unconditional single assignment")
            continue
        if conditions and method == "constant":
            fail(module, statement, "Definition constants must remain unconditional")
        if method in ("record", "child") and id(call) in record_calls:
            continue
        if method in ("record", "owner_reference") and isinstance(statement, ast.Expr) and id(call) in optional_records:
            allowed.add(id(call.func.value))
            optional_members.add(absent_record(call))
        elif (method == "owner_reference" and isinstance(statement, ast.Expr)
              and constructor.name == "__init__" and not scope_paths[scope]
              and not conditions and (absent_name := absent_record(call)) is not None):
            # A constructor can initialize a later declared owner port to None.
            # Complete package admission must find its typed preparation binding.
            add(absent_name, dict(kind="record", optional=True, initial_owner_absence=True,
                                 scope_allocation=origin(scope)), statement)
            allowed.add(id(call.func.value))
        elif method == "owner_static" and isinstance(statement, ast.Expr):
            from taichi_forge_runtime._static_values import owner_static_domain

            if (conditions or scope_paths[scope] or len(call.args) != 2
                    or len(call.keywords) != 1 or call.keywords[0].arg != "choices"):
                fail(module, call, "owner_static requires an unconditional input, member and choices")
            try:
                reference, member_path = map(ast.literal_eval, call.args)
                keys = owner_static_domain(reference, member_path, ast.literal_eval(call.keywords[0].value))
            except (TypeError, ValueError) as error:
                fail(module, call, f"Invalid owner_static literal domain: {error}")
            source = declarations.get(reference, {})
            if (source.get("kind") != "owner_input" or source.get("conditions")
                    or source.get("optional_input") or "input_parameter" not in source):
                fail(module, call, "owner_static requires a declared owner input")
            domains = source.setdefault("owner_static_choices", {})
            if member_path in domains:
                fail(module, call, f"Duplicate owner_static for {reference}.{member_path}")
            domains[member_path] = keys
            allowed.add(id(call.func.value))
        elif method in ("static", "static_dtype") and isinstance(statement, ast.Expr):
            declare_static(scope, call, statement, conditions)
        elif method == "constant" and isinstance(statement, ast.Expr):
            continue  # Definition values were proven before reading Field shapes.
        elif method == "value" and isinstance(statement, ast.Expr):
            if statement.lineno < scopes[scope].lineno:
                fail(module, statement, "Value declaration precedes its resource scope")
            args = dict(zip(("name", "dtype"), call.args))
            if len(call.args) > 2 or any(
                k.arg not in ("name", "dtype", "affects_plan", "kernel_only") or k.arg in args for k in call.keywords
            ):
                fail(module, statement, "ResourceScope.value requires explicit name and dtype")
            args.update((k.arg, k.value) for k in call.keywords)
            plan_option = args.pop("affects_plan", ast.Constant(False))
            if not isinstance(plan_option, ast.Constant) or type(plan_option.value) is not bool:
                fail(module, statement, "ResourceScope.value affects_plan requires a literal bool")
            kernel_only = args.pop("kernel_only", ast.Constant(False))
            if not isinstance(kernel_only, ast.Constant) or type(kernel_only.value) is not bool:
                fail(module, statement, "ResourceScope.value kernel_only requires a literal bool")
            if kernel_only.value and not plan_option.value:
                fail(module, statement, "ResourceScope.value kernel_only requires affects_plan=True")
            name = args.get("name")
            if not (
                set(args) == {"name", "dtype"}
                and isinstance(name, ast.Constant)
                and isinstance(name.value, str)
                and name.value.isidentifier()
            ):
                fail(module, statement, "ResourceScope.value requires a literal attribute name and fixed type")
            allowed.add(id(call.func.value))
            try:
                dtype = expand_local_type(args["dtype"], local_types, kind)
            except ValueError as error:
                fail(module, call, str(error))
            add(
                member(scope, name.value),
                member_spec(
                    scope,
                    name.value,
                    kind="value",
                    type_node=dtype,
                    **({"conditions": dict(conditions)} if conditions else {}),
                    **({"affects_plan": True} if plan_option.value else {}),
                    **({"kernel_only": True} if kernel_only.value else {}),
                    value_declaration=[statement.lineno, statement.col_offset],
                    scope_allocation=origin(scope),
                ),
                statement,
            )
        elif method in ("owner_sequence", "owner_sequence_reference") and isinstance(statement, ast.Expr):
            if (
                scope_paths[scope]
                or conditions
                or len(call.args) != 2
                or call.keywords
                or not isinstance(call.args[0], ast.Constant)
                or type(call.args[0].value) is not str
                or not call.args[0].value.isidentifier()
                or not isinstance(call.args[1], ast.Attribute)
                or not isinstance(call.args[1].value, ast.Name)
                or call.args[1].value.id != "self"
                or call.args[1].attr != call.args[0].value
                or member_stores.get(call.args[0].value) != 1
            ):
                fail(module, call, "Host owner sequence requires one named constructor assignment")
            add(
                call.args[0].value,
                dict(
                    kind="host_owner_sequence",
                    **({"borrowed_sequence": True} if method == "owner_sequence_reference" else {}),
                    sequence_declaration=[call.lineno, call.col_offset],
                    scope_allocation=origin(scope),
                ),
                call,
            )
            allowed.add(id(call.func.value))
        elif method == "owner_reference" and isinstance(statement, ast.Expr):
            from ..owners.inputs import default_owner_call

            reference = owner_source(call)
            parameter = reference.id if isinstance(reference, ast.Name) else None
            local = local_owner_types.get(parameter)
            selected_type = local[1] if local and local[0] < call.lineno else None
            reference_path = []
            while isinstance(reference, ast.Attribute):
                reference_path.insert(0, reference.attr)
                reference = reference.value
            declared_path = (
                reference_path
                and isinstance(reference, ast.Name)
                and reference.id == "self"
                and {**(earlier or {}), **declarations}.get(reference_path[0], {}).get("kind")
                in ("owner", "owner_input")
            )
            fallback = None
            if parameter in parameter_names and stores[parameter] == 2 and parameter not in deleted:
                fallback = default_owner_call(constructor, parameter, call.lineno)
                if fallback is not None:
                    root = fallback.func
                    while isinstance(root, ast.Attribute):
                        root = root.value
                    if not isinstance(root, ast.Name) or root.id in stores:
                        fail(module, fallback, "Default owner constructor must resolve from an unshadowed source name")
            if (
                scope_paths[scope]
                or len(call.args) != 2
                or call.keywords
                or not isinstance(call.args[0], ast.Constant)
                or type(call.args[0].value) is not str
                or not call.args[0].value.isidentifier()
                or not declared_path
                and selected_type is None
                and (
                    parameter not in parameter_names
                    or parameter in deleted
                    or stores[parameter] != 1
                    and fallback is None
                )
            ):
                fail(module, call, "Owner input requires a named constructor parameter or declared owner path")
            choices = prepared_owner_domains.get(parameter, ())
            choice_contract = {}
            if choices:
                name = call.args[0].value
                guards = {}
                alternatives = []
                for index, owner_type in enumerate(choices):
                    active = {flag: False for flag in guards.values()}
                    if index < len(choices) - 1:
                        flag = f"_forge_package_owner_type_{name}_{index}"
                        add(flag, dict(kind="static", choices=[("bool", False), ("bool", True)],
                                       kernel_only=False, prepared_presence=True, scope_allocation=origin(scope)), call)
                        guards[owner_type] = flag
                        active[flag] = True
                    alternatives.append(dict(kind="owner_input", owner_type=owner_type, conditions=active))
                choice_contract = dict(owner_type=choices[-1], owner_alternatives=alternatives,
                                       prepared_type_guards=guards, input_method=constructor.name)
            add(
                call.args[0].value,
                dict(
                    kind="owner_input",
                    **(choice_contract or ({"owner_type": selected_type} if selected_type else
                                           {"reference_path": reference_path} if declared_path else (
                        {"owner_type": typed_owner_types[parameter], "input_method": constructor.name}
                        if getattr(constructor, "_package_preparation_method", False)
                        and parameter in typed_owner_types else {"input_parameter": parameter}
                    ))),
                    **({"conditions": dict(conditions)} if conditions else {}),
                    reference_declaration=[call.lineno, call.col_offset],
                    scope_allocation=origin(scope),
                    **({"default_constructor_call": fallback} if fallback is not None else {}),
                ),
                call,
            )
            allowed.add(id(call.func.value))
        elif method == "borrow" and isinstance(statement, ast.Expr):
            from collections import ChainMap
            from .borrows import declaration

            keywords = {keyword.arg: keyword.value for keyword in call.keywords}
            if "dtype" in keywords or "shape" in keywords:
                # A Component may choose who owns the input at construction. Both
                # ownership modes project to the same typed definition-package port.
                external, source = keywords.get("external"), keywords.get("source_scope")
                paired_modes = (
                    isinstance(external, ast.Name)
                    and isinstance(source, ast.UnaryOp) and isinstance(source.op, ast.Not)
                    and isinstance(source.operand, ast.Name) and source.operand.id == external.id
                )
                mode = external if external is not None else source
                if (
                    len(call.args) != 2
                    or not isinstance(call.args[0], ast.Constant)
                    or type(call.args[0].value) is not str
                    or not call.args[0].value.isidentifier()
                    or len(keywords) != len(call.keywords)
                    or set(keywords) - {"external", "source_scope", "dtype", "shape", "optional"}
                    or not {"dtype", "shape"} <= keywords.keys()
                    or not (paired_modes or (
                        len({"external", "source_scope"} & keywords.keys()) == 1
                        and isinstance(mode, ast.Constant) and mode.value is True
                    ))
                ):
                    fail(module, call, "Typed borrow requires a name, dtype, shape and external=True or source_scope=True")
                if paired_modes:
                    # Keep the live API's exact-bool check. Invalid inputs are
                    # rejected by Runtime.borrow's normal external-port validation.
                    call.keywords = [keyword for keyword in call.keywords if keyword.arg != "source_scope"]
                    for keyword in call.keywords:
                        if keyword.arg == "external":
                            keyword.value = ast.BoolOp(ast.Or(), [
                                ast.Compare(external, [ast.Is()], [ast.Constant(flag)]) for flag in (True, False)
                            ])
                elif "source_scope" in keywords:
                    # A typed source link keeps its original allocation in a live Component.
                    # Definition packages admit the same zero-copy member through its typed port.
                    for keyword in call.keywords:
                        if keyword.arg == "source_scope":
                            keyword.arg = "external"
                optional = keywords.get("optional", ast.Constant(False))
                if not isinstance(optional, ast.Constant) or type(optional.value) is not bool:
                    fail(module, optional, "Typed external optional flag must be a literal boolean")
                presence = "_forge_package_port_present_" + member(scope, call.args[0].value)
                if optional.value:
                    add(
                        presence,
                        dict(kind="value", dtype="i32", input_presence=True),
                        call,
                    )
                shape, shape_policy = declared_shape(scope, keywords["shape"])
                dtype, dtype_policy = declared_dtype(scope, keywords["dtype"], allow_choice=True)
                shapes = (shape,) if shape_policy is None else (shape_policy["if_true"], shape_policy["if_false"])
                if any(not isinstance(branch, tuple) or any(not isinstance(axis, Extent) for axis in branch)
                       for branch in shapes):
                    fail(module, call, "Typed external shape requires declared dimensions or integer constants")
                add(
                    member(scope, call.args[0].value),
                    member_spec(
                        scope,
                        call.args[0].value,
                        kind="ndarray",
                        external=True,
                        **({"conditions": dict(conditions)} if conditions else {}),
                        type_node=dtype,
                        **({"dtype_policy": dtype_policy} if dtype_policy else {}),
                        ndim=len(shape),
                        shape_expressions=[axis.expression for axis in shape],
                        **({"shape_policy": {
                            **shape_policy,
                            **{key: [axis.expression for axis in shape_policy[key]]
                               for key in ("if_true", "if_false")},
                        }} if shape_policy else {}),
                        borrow_declaration=[call.lineno, call.col_offset],
                        scope_allocation=origin(scope),
                        **(
                            {
                                "optional_input": True,
                                "input_presence_attribute": presence,
                            }
                            if optional.value
                            else {}
                        ),
                    ),
                    call,
                )
                allowed.add(id(call.func.value))
                continue

            name, spec = declaration(
                call,
                scope_paths[scope],
                ChainMap(declarations, earlier or {}),
                dimension,
                lambda node, message: fail(module, node, message),
                preparation=getattr(constructor, "_package_preparation_method", False),
                namespace_check=lambda value: namespace_check(scope, value, call),
                conditions=conditions,
            )
            if "input_expression" in spec:
                spec["input_method"] = constructor.name
                expression = spec["input_expression"]
                if (
                    isinstance(expression, ast.Attribute)
                    and isinstance(expression.value, ast.Name)
                    and expression.value.id == "self"
                ):
                    assignments = [
                        prior
                        for prior in constructor.body
                        if isinstance(prior, ast.Assign)
                        and len(prior.targets) == 1
                        and ast.dump(prior.targets[0]).replace("Store()", "Load()") == ast.dump(expression)
                        and prior.lineno < call.lineno
                    ]
                    if not assignments and not member_stores.get(expression.attr):
                        from .borrows import prepared_alias_source

                        spec["input_method"], spec["input_expression"] = prepared_alias_source(
                            owner_node, constructor, expression, lambda node, message: fail(module, node, message)
                        )
                    elif len(assignments) != 1 or member_stores.get(expression.attr) != 1:
                        fail(module, call, "Prepared input alias requires one preceding source assignment")
                    else:
                        spec["input_expression"] = assignments[0].value
                if getattr(call, "_package_optional_borrow", False):
                    spec["optional_input"] = True
            parameter = spec.get("input_parameter")
            if parameter is not None and (parameter not in parameter_names or stores[parameter] != 1):
                fail(module, call, "Borrowed input requires an unmodified constructor parameter")
            if parameter is not None and getattr(call, "_package_optional_borrow", False):
                spec["optional_capable"] = True
            if parameter is not None and getattr(call, "_package_field_obligation", False):
                spec["field_obligation"] = True
            if getattr(call, "_package_nonstruct_borrow", False):
                spec["nonstruct_input"] = True
            if conditions:
                if parameter is None:
                    spec["conditions"] = dict(conditions)
                elif not (
                    parameter is not None
                    and len(conditions) == 1
                    and all(
                        expected is True
                        and declarations[key].get("presence_nonnull")
                        and declarations[key].get("presence_parameter") == parameter
                        for key, expected in conditions.items()
                    )
                ):
                    fail(module, call, "Conditional borrow requires that input's proven non-None branch")
                else:
                    spec.update(conditions=dict(conditions), optional_input=True)
            prior_input_binding = (
                parameter is not None
                and member_stores.get(name, 0) == 1
                and any(
                    isinstance(prior, ast.Assign)
                    and len(prior.targets) == 1
                    and isinstance(prior.targets[0], ast.Attribute)
                    and prior.targets[0].attr == name
                    and isinstance(prior.targets[0].value, ast.Name)
                    and prior.targets[0].value.id == "self"
                    and isinstance(prior.value, ast.Name)
                    and prior.value.id == parameter
                    and prior.lineno < call.lineno
                    for prior in constructor.body
                )
            )
            if (
                not scope_paths[scope]
                and member_stores.get(name, 0)
                and not prior_input_binding
                and "input_expression" not in spec
            ):
                fail(module, call, "Borrowed Field cannot replace an existing owner attribute")
            spec["scope_allocation"] = origin(scope)
            add(name, spec, call)
            allowed.add(id(call.func.value))
        elif method == "require_le" and isinstance(statement, ast.Expr):
            from taichi_forge_runtime._dimensions import validate_constraints

            if not (
                len(call.args) == 3
                and len(call.keywords) == 1
                and call.keywords[0].arg == "when"
                and isinstance(call.args[0], ast.Constant)
                and type(call.args[0].value) is str
                and call.args[0].value.isidentifier()
                and isinstance(call.keywords[0].value, ast.Constant)
                and type(call.keywords[0].value.value) is str
                and call.keywords[0].value.value.isidentifier()
            ):
                fail(module, call, "Dimension constraint requires a literal name, declared expressions and trigger")
            # require_le receives Extent objects (or literal constants) in
            # ordinary Python. A raw member read is an integer snapshot, not a
            # symbolic constraint, even if layouts use that declared member.
            allow_member_dimensions = False
            try:
                left, right = dimension(call.args[1]), dimension(call.args[2])
            finally:
                allow_member_dimensions = True
            if not isinstance(left, Extent) or not isinstance(right, Extent):
                fail(module, call, "Dimension constraint requires the declared dimension algebra")
            namespace_check(scope, (left, right), call)
            trigger = member(scope, call.keywords[0].value.value)
            name = member(scope, call.args[0].value)
            spec = dict(left=left.expression, right=right.expression, when=trigger)
            dimensions = {k for k, v in declarations.items() if v["kind"] == "dimension"}
            roles = {
                k
                for k, v in declarations.items()
                if v["kind"] in ("dimension", "value", "dense_field", "ndarray", "borrowed_field")
            }
            try:
                validate_constraints({name: spec}, dimensions, roles)
            except ValueError as error:
                fail(module, call, str(error))
            trigger_conditions = declarations[trigger].get("conditions", {})
            if any(trigger_conditions.get(key) is not value for key, value in conditions.items()):
                fail(module, call, "Dimension constraint must apply whenever its trigger is present")
            for dependency in extent_dependencies(left.expression) | extent_dependencies(right.expression):
                if any(trigger_conditions.get(key) is not value
                       for key, value in declarations[dependency].get("conditions", {}).items()):
                    fail(module, call, "Dimension constraint depends on a dimension absent from its trigger")
            constraints = declarations[trigger].setdefault("constraints", {})
            if name in constraint_declarations and constraint_declarations[name] != spec:
                fail(module, call, "Dimension constraint already has another declaration")
            constraint_declarations[name] = spec
            constraints[name] = dict(spec=spec, source=[module, statement.lineno])
            allowed.add(id(call.func.value))
        elif method == "dense":
            if scope_paths[scope]:
                fail(module, call, "A record describes existing members and cannot allocate a Dense group")
            if not (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and stores[statement.targets[0].id] == 1
                and len(call.args) == 2
                and not call.keywords
                and statement.lineno > scopes[scope].lineno
                and (
                    scope_groups[scope] not in builders
                    or statement.lineno < builders[scope_groups[scope]]["finalization"][0]
                )
            ):
                fail(module, statement, "Declared Dense placement requires one local alias and explicit axes/shape")
            axes = qualified_kind(call.args[0], kind)
            if axes not in ("i", "ij", "ijk", "ijkl"):
                fail(module, call.args[0], "Declared Dense placement requires canonical ordered axes")
            shape = dimension(call.args[1])
            namespace_check(scope, shape, call)
            shape = (shape,) if isinstance(shape, Extent) else shape
            if not isinstance(shape, tuple) or len(shape) != len(axes):
                fail(module, call, "Declared Dense placement rank differs from its declared axes")
            alias = statement.targets[0].id
            placements[alias] = dict(
                shape=shape,
                group=scope_groups[scope],
                axes=axes,
                declaration=[statement.lineno, statement.col_offset],
                expression=ast.unparse(call.args[1]),
                conditions=dict(conditions),
            )
            allowed.add(id(call.func.value))
        elif method == "field_like":
            targets = statement.targets if isinstance(statement, ast.Assign) else []
            target = targets[0] if len(targets) == 1 else None
            if (
                scope_paths[scope]
                or conditions
                or (
                    scope_groups[scope] in builders
                    and statement.lineno >= builders[scope_groups[scope]]["finalization"][0]
                )
                or not isinstance(target, ast.Attribute)
                or not isinstance(target.value, ast.Name)
                or scope_binding(target.value) not in scopes
                or member_stores[target.attr] != 1
                or len(call.args) != 1
                or any(k.arg not in ("layout", "initialization") for k in call.keywords)
            ):
                fail(
                    module,
                    statement,
                    "field_like requires one unconditional scoped allocation and a declared source",
                )
            layout = "AOS"
            for keyword in call.keywords:
                if keyword.arg == "layout":
                    layout = {"Layout.AOS": "AOS", "Layout.SOA": "SOA"}.get(qualified_kind(keyword.value, kind))
                    if layout is None:
                        fail(
                            module,
                            call,
                            "field_like layout requires the original AOS/SOA enum",
                        )
                elif not isinstance(keyword.value, ast.Constant) or keyword.value.value not in (
                    "zero",
                    "consumer_explicit",
                ):
                    fail(
                        module,
                        call,
                        "field_like initialization requires zero/consumer_explicit",
                    )
            source, path = call.args[0], []
            while isinstance(source, ast.Attribute):
                path.insert(0, source.attr)
                source = source.value
            if not isinstance(source, ast.Name) or source.id != "self" or not path:
                fail(
                    module,
                    call,
                    "field_like source requires a declared self allocation or owner path",
                )
            allowed.update((id(target.value), id(call.func.value)))
            add(
                target.attr,
                dict(
                    kind="field_like",
                    source_path=path,
                    layout=layout,
                    allocation=[statement.lineno, statement.col_offset],
                    scope_allocation=origin(scope),
                    group=scope_groups[scope],
                    **({"group_builder": builders[scope_groups[scope]]} if scope_groups[scope] in builders else {}),
                ),
                statement,
            )
        elif method in ("field", "vector_field", "matrix_field", "struct_field", "ndarray"):
            alias_checks.clear()
            if scope_paths[scope]:
                fail(module, call, "A record describes existing members and cannot allocate Fields")
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else ([statement.target] if isinstance(statement, ast.AnnAssign) else [])
            )
            target = targets[0] if len(targets) == 1 else None
            if not (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and (target.value.id == "self" or scope_binding(target.value) in scopes)
                and statement.lineno > scopes[scope].lineno
                and (
                    member_stores[target.attr] == 1
                    or (
                        conditions
                        and member_stores[target.attr] == 2
                        and any(
                            isinstance(n, ast.Assign)
                            and isinstance(n.value, ast.Constant)
                            and n.value.value is None
                            and n.lineno < statement.lineno
                            and any(
                                isinstance(initial, ast.Attribute)
                                and isinstance(initial.value, ast.Name)
                                and initial.value.id == "self"
                                and initial.attr == target.attr
                                for initial in n.targets
                            )
                            for n in constructor.body
                        )
                    )
                )
            ):
                fail(module, statement, "ResourceScope Field requires one unconditional owner attribute")
            if scope_binding(target.value) in scopes:
                allowed.add(id(target.value))
            allowed.add(id(call.func.value))
            normalized = copy.deepcopy(call)
            normalized.keywords = [
                k
                for k in call.keywords
                if k.arg not in ("initialization", "placement", "layout", "member_initialization")
            ]
            layout = "AOS"
            if method == "struct_field":
                layouts = [k.value for k in call.keywords if k.arg == "layout"]
                if layouts:
                    layout = {"Layout.AOS": "AOS", "Layout.SOA": "SOA"}.get(qualified_kind(layouts[0], kind))
                    if len(layouts) != 1 or layout is None:
                        fail(module, call, "Struct Field layout requires the original AOS/SOA enum")
                if layout == "SOA" and any(k.arg == "placement" for k in call.keywords):
                    fail(module, call, "SOA Struct Fields require separate ordinary member placements")
            elif any(k.arg == "layout" for k in call.keywords):
                fail(module, call, "Package Field declarations currently require plain default AOS layout")
            if method != "struct_field" and any(k.arg == "member_initialization" for k in call.keywords):
                fail(module, call, "Member initialization requires a Struct Field")
            for keyword in call.keywords:
                if keyword.arg == "initialization" and not (
                    isinstance(keyword.value, ast.Constant) and keyword.value.value in ("zero", "consumer_explicit")
                ):
                    fail(module, keyword, "Field initialization requires its existing zero/consumer_explicit policy")
            role = {
                "field": "field",
                "ndarray": "field",
                "vector_field": "Vector.field",
                "matrix_field": "Matrix.field",
                "struct_field": "Struct.field",
            }[method]
            dtype, shape_node = field_type_shape(normalized, role, module, fail)
            # A scope forwards its owner's declared dtype, just as it forwards
            # dimensions. Keep the existing type-domain proof and owner path.
            def dtype_path(node):
                if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name):
                    return None
                binding = scope_binding(node.value)
                if binding not in scopes:
                    return None
                identity = member(binding, node.attr)
                spec = declarations.get(identity, (earlier or {}).get(identity, {}))
                if not spec.get("static_dtype"):
                    return None
                return (*scope_paths[binding], node.attr)

            for node in ast.walk(call):
                if dtype_path(node) is not None:
                    allowed.add(id(node.value))

            class ScopeDtype(ast.NodeTransformer):
                def visit_Attribute(self, node):
                    path = dtype_path(node)
                    if path is None:
                        return self.generic_visit(node)
                    value = ast.Name("self", ast.Load())
                    for part in path:
                        value = ast.Attribute(value, part, ast.Load())
                    return ast.copy_location(value, node)

            dtype = ScopeDtype().visit(dtype)
            source_type = copy.deepcopy(dtype)
            local_type = any(
                isinstance(n, ast.Name) and (n.id in local_types or hasattr(n, "_package_forwarded_argument"))
                for n in ast.walk(dtype)
            )
            try:
                dtype = expand_local_type(dtype, local_types, kind)
            except ValueError as error:
                fail(module, call, str(error))
            dtype, dtype_policy = declared_dtype(scope, dtype, allow_choice=method in ("field", "ndarray"))
            if dtype_policy is not None:
                local_type = True
            # Use original shape nodes for declaration provenance.
            original_args = dict(
                zip(
                    {
                        "field": ("dtype", "shape"),
                        "ndarray": ("dtype",),
                        "vector_field": ("n", "dtype", "shape"),
                        "matrix_field": ("n", "m", "dtype", "shape"),
                        "struct_field": ("members", "shape"),
                    }[method],
                    call.args,
                )
            )
            original_args.update((k.arg, k.value) for k in call.keywords)
            shape_node = original_args["shape"]
            if owner_member(original_args.get("placement")) in storage_nodes:
                sparse_axes.update(ast.walk(shape_node))
            shape, shape_policy = declared_shape(scope, shape_node)
            if not isinstance(shape, tuple):
                fail(module, shape_node, "ResourceScope Field shape requires declared dimensions and their algebra")
            if method == "ndarray":
                if (
                    len(call.args) > 1
                    or not shape
                    or shape_policy
                    or any(keyword.arg not in ("dtype", "shape", "initialization") for keyword in call.keywords)
                ):
                    fail(module, call, "ResourceScope ndarray requires dtype and a declared fixed-rank shape")
                policy = original_args.get("initialization")
                if policy is None:
                    policy = next(
                        (keyword.value for keyword in scopes[scope].value.keywords if keyword.arg == "initialization"),
                        ast.Constant("consumer_explicit"),
                    )
                add(
                    target.attr,
                    dict(
                        kind="ndarray",
                        type_node=dtype,
                        **({"dtype_policy": dtype_policy} if dtype_policy else {}),
                        ndim=len(shape),
                        array_extents=[extent.expression for extent in shape],
                        initialization=policy.value,
                        allocation=[statement.lineno, statement.col_offset],
                        scope_allocation=origin(scope),
                        **({"conditions": dict(conditions)} if conditions else {}),
                    ),
                    statement,
                )
                continue
            order_policy = None
            order_nodes = [keyword.value for keyword in call.keywords if keyword.arg == "order"]
            order_call = call
            if len(order_nodes) == 1 and isinstance(order_nodes[0], ast.IfExp):
                choice = order_nodes[0]
                test, invert = choice.test, False
                if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                    test, invert = test.operand, True
                name = (
                    test.attr
                    if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name) and test.value.id == "self"
                    else None
                )
                declaration = declarations.get(name, {})
                if not (
                    declaration.get("kind") == "static"
                    and {tuple(value) for value in declaration["choices"]} == {("bool", False), ("bool", True)}
                    and not declaration["kernel_only"]
                    and not declaration.get("conditions")
                ):
                    fail(
                        module, choice, "Field order selection requires an unconditional declared boolean owner static"
                    )
                if scope_binding(test.value) in scopes:
                    allowed.add(id(test.value))
                alternatives = []
                for branch in (choice.body, choice.orelse):
                    branch_call = copy.deepcopy(call)
                    for keyword in branch_call.keywords:
                        if keyword.arg == "order":
                            keyword.value = copy.deepcopy(branch)
                    alternatives.append(field_order(branch_call, len(shape), module, fail))
                if invert:
                    alternatives.reverse()
                order_policy = dict(condition=name, if_true=alternatives[0], if_false=alternatives[1])
                order_call = copy.deepcopy(call)
                for keyword in order_call.keywords:
                    if keyword.arg == "order":
                        keyword.value = ast.Constant(alternatives[0])
                if not shape or method == "struct_field" or conditions:
                    fail(module, choice, "Field order selection requires an unconditional nonempty AOS Field")
            order = field_order(order_call, len(shape), module, fail)
            group = scope_groups[scope]
            if group in builders and statement.lineno >= builders[group]["finalization"][0]:
                fail(module, statement, "Resource declaration follows FieldsBuilder finalization")
            placement_node = original_args.get("placement")
            placement = None
            sparse = storage_nodes.get(owner_member(placement_node))
            if sparse is not None:
                if (order is not None or order_policy is not None or layout == "SOA"
                        or shape_policy or not placement_matches(shape, sparse["shape"])):
                    fail(module, call, "Sparse Field shape must retain its native placement dimension relations")
                group = sparse["group"]
            elif placement_node is not None:
                if order is not None or order_policy is not None:
                    fail(module, placement_node, "Explicit placement already determines the Field index order")
                placement = placements.get(placement_node.id) if isinstance(placement_node, ast.Name) else None
                if (
                    placement is None
                    or placement["group"] != group
                    or placement["shape"] != shape
                    or placement["declaration"][0] >= statement.lineno
                    or any(conditions.get(key) is not value for key, value in placement["conditions"].items())
                ):
                    fail(module, placement_node, "Field placement must retain its declared group and extent relations")
                allowed.add(id(placement_node))
            extents, expressions, sources = [], {}, {}

            def project_extent(extent, node):
                expression = extent.expression
                if not extent_dependencies(expression):
                    value = evaluate_extent(expression, lambda _: None)
                    if value <= 0:
                        fail(module, node, "Field extents must be positive")
                    return value
                key = "_forge_package_extent_" + hashlib.sha256(repr(expression).encode()).hexdigest()
                expressions[key] = expression
                sources[key] = f"_forge_package_runtime.extent({expression!r}, self)"
                return key

            extents = [project_extent(extent, shape_node) for extent in shape]
            if shape_policy:
                if order_nodes or placement is not None:
                    fail(module, call, "Field shape selection requires independent dense placement")
                shape_policy = {
                    **shape_policy,
                    **{
                        key: [project_extent(extent, shape_node) for extent in shape_policy[key]]
                        for key in ("if_true", "if_false")
                    },
                }

            def model_axis(node):
                extent = dimension(node)
                if isinstance(extent, Extent):
                    used_model_dimensions.update(extent_dependencies(extent.expression))
                    return project_extent(extent, node)
                return None

            project_tensor_axes(dtype, kind, model_axis)
            add(
                target.attr,
                dict(
                    kind="dense_field",
                    type_node=dtype,
                    **({"local_type_source": source_type} if local_type else {}),
                    **(
                        {
                            "member_initialization_node": original_args["member_initialization"],
                            "member_initialization_source": source_type,
                        }
                        if "member_initialization" in original_args
                        else {}
                    ),
                    shape=extents,
                    **({"dtype_policy": dtype_policy} if dtype_policy else {}),
                    **({"shape_policy": shape_policy} if shape_policy else {}),
                    **({"order": order} if order is not None else {}),
                    **(
                        {"order_policy": order_policy, "order_source": copy.deepcopy(order_nodes[0])}
                        if order_policy
                        else {}
                    ),
                    dimension_sources=sources,
                    dimension_expressions=expressions,
                    **({"storage_nodes": sparse["chain"]} if sparse else {}),
                    **({"dimension_alias_checks": dict(alias_checks)} if alias_checks else {}),
                    allocation=[statement.lineno, statement.col_offset],
                    scope_allocation=origin(scope),
                    group=group,
                    **({"struct_field": True, "layout": layout} if method == "struct_field" else {}),
                    **({"conditions": dict(conditions)} if conditions else {}),
                    **({"group_builder": builders[group]} if group in builders else {}),
                    **(
                        {
                            "placement": {k: v for k, v in placement.items() if k != "shape"},
                            "placement_alias": placement_node.id,
                        }
                        if placement is not None
                        else {}
                    ),
                ),
                statement,
            )
            if conditions and not getattr(target, "_package_storage_choice", False):
                conditional_fields.add(target.attr)
        elif isinstance(statement, ast.Expr) and method in (
            "dim",
            "parent_dim",
            "owner_dim",
            "sequence_dim",
            "derived_dim",
            "power_of_two_dim",
        ):
            dimension(call)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Attribute):
                target = targets[0]
                receiver = scope_binding(target.value)
                if receiver in scopes and not scope_paths[receiver]:
                    scope_writes.append(target)
                    if (
                        isinstance(statement.value, ast.Name)
                        and statement.value.id in typed_owner_parameters
                        and stores[statement.value.id] == 1
                        and statement.value.id not in deleted
                        and target.attr not in declarations
                        and target.attr not in (earlier or {})
                    ):
                        if member_stores[target.attr] != 1:
                            fail(module, statement, "Scoped owner input requires one unmodified constructor assignment")
                        add(
                            target.attr,
                            dict(
                                kind="owner_input",
                                input_parameter=statement.value.id,
                                reference_assignment=[statement.lineno, statement.col_offset],
                                scope_allocation=origin(receiver),
                                **({"conditions": dict(conditions)} if conditions else {}),
                            ),
                            statement,
                        )
                        allowed.add(id(target.value))
                    construction = statement.value
                    if isinstance(construction, ast.Name):
                        construction = child_constructor_aliases.get(construction.id)
                    if isinstance(construction, ast.Call):
                        from ..sources.factories import _source_value
                        import inspect

                        cls = _source_value(construction.func, namespace)
                        if inspect.isclass(cls):
                            root = construction.func
                            while isinstance(root, ast.Attribute):
                                root = root.value
                            if not isinstance(root, ast.Name) or root.id in stores:
                                fail(module, statement, "Declared child owner requires an unshadowed class definition")
                            child_stores.setdefault(target.attr, []).append(statement)
                            add(
                                target.attr,
                                dict(
                                    kind="owner",
                                    owner_type=cls.__module__ + "." + cls.__qualname__,
                                    constructor_call=copy.deepcopy(construction),
                                    scope_allocation=origin(receiver),
                                    **({"conditions": dict(conditions)} if conditions else {}),
                                ),
                                statement,
                            )
            if len(targets) == 1 and isinstance(targets[0], (ast.Name, ast.Tuple, ast.List)):
                target = targets[0]
                expression = statement.value
                if (
                    isinstance(target, ast.Name)
                    and not conditions
                    and stores[target.id] == 1
                    and target.id not in deleted
                ):
                    # Normal preparation may configure a freshly constructed
                    # child before publishing it. Preserve that Host ordering;
                    # only project its unique, unconditional constructor site.
                    # Reassigned/deleted aliases and conditional constructions
                    # cannot establish this ownership provenance.
                    if isinstance(expression, ast.Call) and statement in constructor.body:
                        child_constructor_aliases[target.id] = expression
                    if qualified_kind(expression, kind) in ("types.vector", "types.matrix", "types.struct") or (
                        isinstance(expression, ast.Name) and expression.id in local_types
                    ):
                        local_types[target.id] = expand_local_type(expression, local_types, kind)
                if (isinstance(target, ast.Name) and stores[target.id] == 1 and target.id not in deleted
                        and isinstance(expression, (ast.IfExp, ast.Name))):
                    shape_aliases[target.id] = expression
                    alias_conditions[target.id] = dict(conditions)
                if isinstance(target, (ast.Tuple, ast.List)) and isinstance(expression, ast.GeneratorExp):
                    # Tuple unpacking consumes the same literal-name generator
                    # once. Reuse the existing proof; do not run the generator.
                    expression = ast.Call(ast.Name("tuple", ast.Load()), [expression], [])
                value = dimension(expression)
                if context_reads and isinstance(target, ast.Name) and isinstance(value, Extent):
                    context_extents[target] = value
                # Local integer aliases are often read before the resource
                # helper declares their dimensions. Retain only expression
                # provenance, then resolve against declarations at use. No
                # constructor or attribute getter is executed at export.
                names = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
                expressions = (
                    expression.elts
                    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(expression, (ast.Tuple, ast.List))
                    else [expression]
                )
                deferred = value is None or any(
                    isinstance(n, ast.Name) and n.id in deferred_aliases for n in ast.walk(expression)
                )
                if deferred and len(names) == len(expressions):
                    for name, source in zip(names, expressions):
                        if (
                            isinstance(name, ast.Name)
                            and stores[name.id] == 1
                            and name.id not in deleted
                            and isinstance(source, (ast.Attribute, ast.Name, ast.BinOp))
                            and not any(isinstance(n, (ast.Call, ast.Subscript)) for n in ast.walk(source))
                        ):
                            deferred_aliases[name.id] = source
                            alias_conditions[name.id] = dict(conditions)
                if value is not None:
                    names = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
                    values = (
                        value if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, tuple) else (value,)
                    )
                    if len(names) != len(values):
                        continue
                    for name, value in zip(names, values):
                        if not isinstance(name, ast.Name) or stores[name.id] != 1 + int(name.id in parameter_names):
                            continue
                        aliases[name.id] = value
                        alias_conditions[name.id] = dict(conditions)

    for name, statements in child_stores.items():
        initial_none = any(
            isinstance(prior, ast.Assign)
            and len(prior.targets) == 1
            and isinstance(prior.targets[0], ast.Attribute)
            and isinstance(prior.targets[0].value, ast.Name)
            and prior.targets[0].value.id == "self"
            and prior.targets[0].attr == name
            and isinstance(prior.value, ast.Constant)
            and prior.value.value is None
            and prior.lineno < min(s.lineno for s in statements)
            for prior in constructor.body
        )
        if member_stores[name] != len(statements) + int(initial_none):
            fail(module, statements[0], "Declared child owner requires one construction and optional None default")
    for target in scope_writes:
        if declarations.get(target.attr, {}).get("kind") in ("dimension", "value", "static", "constant", "owner"):
            allowed.add(id(target.value))
    # Normal Host preparation may read a declared scalar through its scope.
    # Permit that forwarded value, never escape the declaration handle itself.
    def scalar_read(receiver, name):
        binding = scope_binding(receiver)
        if binding in scopes:
            identity = member(binding, name)
            spec = declarations.get(identity, (earlier or {}).get(identity, {}))
            if spec.get("kind") in ("dimension", "value", "static", "constant") and not spec.get("conditions"):
                allowed.add(id(receiver))

    getattr_shadowed = namespace.get("getattr", getattr) is not getattr or any(
        isinstance(node, ast.Name)
        and node.id == "getattr"
        and not isinstance(node.ctx, ast.Load)
        or isinstance(node, ast.arg)
        and node.arg == "getattr"
        or isinstance(node, ast.alias)
        and (node.asname or node.name.split(".")[0]) == "getattr"
        for node in ast.walk(constructor)
    )
    for node in ast.walk(constructor):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name):
            scalar_read(node.value, node.attr)
        elif (
            not getattr_shadowed
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) in (2, 3)
            and not node.keywords
            and isinstance(node.args[0], ast.Name)
            and isinstance(node.args[1], ast.Constant)
            and type(node.args[1].value) is str
        ):
            scalar_read(node.args[0], node.args[1].value)
    for node in ast.walk(constructor):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in placements
            and id(node) not in allowed
        ):
            fail(
                module,
                node,
                "Declared Dense placement may only be used by its scoped Field allocations",
            )
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and (scope_binding(node) in scopes or node.id in context_stores and id(node) not in context_bindings)
            and id(node) not in allowed
        ):
            fail(
                module,
                node,
                "ResourceScope use requires an unconditional supported resource declaration",
            )
    for name, placement in placements.items():
        members = [item for item in declarations.values() if item.get("placement_alias") == name]
        if not members:
            fail(module, constructor, "Unused Dense placement requires an explicit resource closure")
        if not any(
            all(placement["conditions"].get(key) is value for key, value in item.get("conditions", {}).items())
            for item in members
        ):
            fail(module, constructor, "Declared Dense placement requires a member whenever its branch is active")
    sparse_guards = {}
    for item in declarations.values():
        if item.get("storage_nodes"):
            guards = sparse_guards.setdefault(item["group"], set())
            guards.update(item.get("conditions", ()))
            for node in item["storage_nodes"]:
                for expression in (*node["shape_expressions"], *node.get("option_expressions", {}).values()):
                    guards.update(key for key in extent_dependencies(expression)
                                  if declarations.get(key, {}).get("kind") == "static")
    for item in declarations.values():
        if item.get("storage_nodes"):
            item["storage_flags"] = sorted(sparse_guards[item["group"]])
    for name in conditional_fields:
        group = declarations[name]["group"]
        group_conditions = builders.get(group, {}).get("conditions", initial_conditions)
        if not any(
            item["kind"] == "dense_field"
            and item.get("group") == group
            and item.get("conditions", {}) == group_conditions
            for item in declarations.values()
        ):
            fail(module, constructor, "Conditional Dense groups currently require an unconditional member")
    for name in optional_members:
        declarations[name]["optional_presence"] = True
    for name, call in model_candidates.items():
        if name not in used_model_dimensions:
            fail(
                module,
                call,
                "Static domain inferred from a member requires a proven model tensor axis; otherwise use literal choices",
            )
    for call in (node for node in ast.walk(constructor) if isinstance(node, ast.Call)):
        if id(call) in record_calls or operation(call)[1] in (
            "record",
            "borrow",
            "dim",
            "parent_dim",
            "value",
            "static",
            "require_le",
        ):
            call._package_resource_metadata = True
    for name, call in input_guards.items():
        source = declarations.get(name, (earlier or {}).get(name, {}))
        if source.get("kind") != "owner_input" or "input_parameter" not in source:
            fail(module, call, "Conditional choices require a declared owner input")
    return finish(declarations)
