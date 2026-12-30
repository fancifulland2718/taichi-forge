"""Classify package configuration before visiting its finite code domain.

Only producer-side syntax and declaration facts are inspected here. Consumers
receive scalar contracts and compiled control flow, never these syntax trees.
Unproven structural uses keep the ordinary finite specialization contract.
"""

import ast
import copy
import re
from types import FunctionType, ModuleType

from taichi_forge.lang.ast._uniform_schedule import (
    _bound, helper_call_name, scalar_statement, schedule_value_parameters, terminal_value_branch,
    uniform_range_schedule, uniform_range_statements,
)


def _receiver_path(expression, receiver):
    """Return the member path from an instance parameter, or None for an unknown receiver."""
    path = []
    while isinstance(expression, ast.Attribute):
        path.append(expression.attr)
        expression = expression.value
    if isinstance(expression, ast.Name) and expression.id == receiver:
        return tuple(reversed(path))
    return None


def _in_arm(node, statements, parents):
    # A terminal choice may use a fall-through tail as its second arm. Follow
    # the existing lexical links to the statements in that view, even when
    # their parent is the function itself.
    while node is not None:
        if isinstance(node, ast.stmt) and node in statements:
            return True
        node = parents.get(id(node))
    return False


def _suite_parents(tree):
    # A def/class can occur only in a statement suite. Its qualification
    # never needs parent pointers for expressions in unrelated Host code.
    parents = {}
    pending = [tree]
    while pending:
        node = pending.pop()
        for field in ("body", "orelse", "finalbody", "handlers", "cases"):
            for child in getattr(node, field, ()):
                parents[id(child)] = node
                pending.append(child)
    return parents


def _independent_dense_copy_loop(loop, receiver):
    # Lowering a guarded range can give it a separate parallel task. Each
    # iteration must own its destination even if the original range was serial.
    if not (isinstance(loop.target, ast.Name) and not loop.orelse and isinstance(loop.iter, ast.Call)
            and isinstance(loop.iter.func, ast.Name) and loop.iter.func.id == 'range'):
        return False
    for statement in loop.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            return False
        for element in (statement.targets[0], statement.value):
            if not (isinstance(element, ast.Subscript) and isinstance(element.value, ast.Attribute)
                    and _receiver_path(element.value, receiver) == (element.value.attr,)
                    and isinstance(element.slice, ast.Name) and element.slice.id == loop.target.id):
                return False
    return True


def _local_guard_fields(node, receiver, parents, kind):
    """Record each access with the positive owner flags protecting that branch."""
    expression = parents.get(id(node))
    if isinstance(expression, ast.BoolOp) and isinstance(expression.op, ast.And):
        operands = expression.values
    else:
        expression, operands = node, (node,)
    call = parents.get(id(expression))
    branch = parents.get(id(call))
    if not (receiver and all(isinstance(flag, ast.Attribute) and
                             _receiver_path(flag, receiver) == (flag.attr,) for flag in operands)
            and isinstance(call, ast.Call) and kind(call.func) == 'static' and call.args == [expression]
            and isinstance(branch, ast.If) and branch.test is call and not branch.orelse):
        return {('*', ())}
    guards = tuple(sorted({flag.attr for flag in operands}))
    fields = set()
    for stmt in branch.body:
        for part in ast.walk(stmt):
            if isinstance(part, ast.stmt) and not isinstance(part, (ast.Assign, ast.AugAssign, ast.For, ast.If)):
                return {('*', ())}
            if isinstance(part, ast.For) and not _independent_dense_copy_loop(part, receiver):
                return {('*', ())}
            if isinstance(part, ast.Call) and not isinstance(parents.get(id(part)), ast.For):
                return {('*', ())}
            if isinstance(part, (ast.Lambda, ast.comprehension)):
                return {('*', ())}
            if isinstance(getattr(part, 'ctx', None), ast.Store):
                if not (isinstance(part, ast.Name) or isinstance(part, ast.Subscript)
                        and isinstance(part.value, ast.Attribute)
                        and _receiver_path(part.value, receiver) == (part.value.attr,)):
                    return {('*', ())}
            if isinstance(part, ast.Attribute):
                if not isinstance(part.value, ast.Name) or part.value.id != receiver:
                    return {('*', ())}
                fields.add((part.attr, guards))
    return fields or {('*', ())}


def _dense_local_copies(function, receiver, fields, parents, kind, reads, stores):
    """Prove ordinary local value copies within their defining DSL suite."""
    if not receiver or receiver in stores or function.args.vararg or function.args.kwarg:
        return set()
    parameters = {arg.arg for arg in (*function.args.posonlyargs, *function.args.args,
                                      *function.args.kwonlyargs)}
    # build_assign_basic initializes a local once and uses _assign thereafter.
    # An earlier binding, static rebind or a use outside this lexical suite
    # could instead make a Python alias visible to a different branch.
    copies = set()
    initializers = {}
    for name in stores.keys() - parameters:
        writes = stores[name]
        if not all(isinstance(parents[id(w)], (ast.Assign, ast.AugAssign))
                   and not (isinstance(parents[id(w)].value, ast.Call)
                            and kind(parents[id(w)].value.func) == "static") for w in writes):
            continue
        first = min(writes, key=lambda w: (w.lineno, w.col_offset))
        initial = parents[id(first)]
        if not isinstance(initial, ast.Assign) or initial.targets != [first]:
            continue
        block = parents[id(initial)]
        if not isinstance(block, (ast.FunctionDef, ast.For, ast.If, ast.While)):
            continue
        suite = block.body if initial in block.body else block.orelse
        if (any(read.lineno <= initial.end_lineno or not _in_arm(read, suite, parents)
                for read in reads.get(name, ()))
                or any(not _in_arm(w, suite, parents) for w in writes)):
            continue
        initializers[name] = first

    def visit(statements, inherited):
        numeric = inherited.copy()
        for stmt in statements:
            if isinstance(stmt, (ast.For, ast.If, ast.While)):
                visit(stmt.body, numeric)
                visit(stmt.orelse, numeric)
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id in initializers):
                continue
            target, value = stmt.targets[0], stmt.value
            if target.id in numeric:
                copies.add(id(target))
                continue
            if initializers[target.id] is not target:
                continue
            # A direct element load is a DSL value. Follow its arithmetic
            # and copies, never the Field object, a helper or a Python tuple.
            origin = value
            while isinstance(origin, ast.BinOp) and isinstance(origin.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                origin = origin.left
            if ((isinstance(origin, ast.Subscript) and isinstance(origin.value, ast.Attribute)
                 and _receiver_path(origin.value, receiver) == (origin.value.attr,)
                 and origin.value.attr in fields)
                    or isinstance(origin, ast.Name) and origin.id in numeric):
                numeric.add(target.id)
                if isinstance(value, ast.Name):
                    copies.add(id(target))

    visit(function.body, set())
    return copies


def _static_predicate(test, receiver):
    """Represent a direct i32/boolean branch as (member, equal, literal)."""
    if len(test.args) != 1 or test.keywords:
        return None
    expr = test.args[0]
    negate = isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not)
    if negate:
        expr = expr.operand
    if isinstance(expr, ast.Compare):
        if (len(expr.ops) != 1 or not isinstance(expr.ops[0], (ast.Eq, ast.NotEq))
                or not isinstance(expr.comparators[0], ast.Constant)
                or type(expr.comparators[0].value) not in (int, bool)):
            return None
        equal = isinstance(expr.ops[0], ast.Eq) != negate
        value = int(expr.comparators[0].value)
        expr = expr.left
    else:
        equal, value = negate, 0
    if (isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)
            and expr.value.id == receiver and -(2**31) <= value < 2**31):
        return expr.attr, equal, value
    return None


def _static_read_guards(attributes, receiver, parents, tests, indirect):
    """Keep a guard only if it dominates every direct read of the member."""
    guards = {}
    for node in attributes:
        name = node.attr
        if name in indirect or guards.get(name) == ():
            continue
        terms = []
        if isinstance(node.value, ast.Name) and node.value.id == receiver:
            child = node
            while (parent := parents.get(id(child))) is not None:
                if parent in tests and child is not parent.test:
                    predicate = tests[parent]
                    if not predicate or predicate[0] == name:
                        terms.clear()
                        break
                    flag, equal, value = predicate
                    terms.append((flag, equal if child in parent.body else not equal, value))
                child = parent
        proof = tuple(reversed(terms))
        guards[name] = proof if guards.get(name, proof) == proof else ()
    return {key: proof for key, proof in guards.items() if proof}


class StaticPreparation:
    def __init__(self, sources, *, method_implementations=None, portable=False, imported_modules=None):
        self._portable = portable
        self._method_implementations = method_implementations or {}
        self.uses = {}
        self._contexts = {}
        self._entry_uses = {}
        self._guarded_reads = {}
        self._functions = {}
        self._parameters = {}
        self._names = {}
        self._syntax = {}
        self._local_values = {}
        self._numeric_locals = {}
        self._value_uses = {}
        self._ambiguous_names = set()
        self._ambiguous_method_names = set()
        self._task_context_cache = {}
        self._task_context_methods = set()
        from taichi_forge.aot._component import _module_final

        dense_guards = {flag for _, _, _, _, _, _, schemas, _ in sources
                        for schema in schemas.values() for item in schema.values()
                        if item['kind'] == 'dense_field' for flag in item.get('conditions', ())} if portable else set()
        functions = []
        function_globals = {}
        namespaces = {}
        # Use the same override order as the owner graph. An inherited body
        # may run on several classes with different implementations of a call.
        receivers = {}
        for methods in self._method_implementations.values():
            for implementation in methods.values():
                receivers.setdefault(implementation, []).append(methods)
        # A shared method may run on several concrete receivers. Use only
        # unconditional dense fields present on every one of them.
        dense, conditional = {}, {}
        if portable:
            schemas = {module + "." + name: schema for module, _, _, _, _, _, owners, _ in sources
                       for name, schema in owners.items()}
            for owner, methods in self._method_implementations.items():
                schema = schemas.get(owner, {})
                direct = all(not item.get("optional")
                             and item["kind"] in ("dense_field", "static", "value", "dimension")
                             for item in schema.values())
                fields = {name for name, item in schema.items()
                          if direct and item["kind"] == "dense_field" and not item.get("conditions")}
                guarded = {name for name, item in schema.items() if item.get("conditions")}
                for identity in methods.values():
                    dense[identity] = dense[identity] & fields if identity in dense else fields
                    if guarded:
                        conditional.setdefault(identity, set()).update(guarded)
        self._dense_copies = set()
        self._qualified_calls = {}
        for module, _, _, _, tree, kind, _, _ in sources:
            namespace = vars(imported_modules[module]) if imported_modules and module in imported_modules else {}
            numeric_finals = {name for name, value in namespace.items()
                              if type(value) in (bool, int, float) and _module_final(namespace, name)}
            tree_parents = _suite_parents(tree)
            for function in ast.walk(tree):
                # Name-based closure analysis must not mistake a shadowing
                # parameter, callable alias or ordinary Host method for a
                # decorated helper. Ambiguity retains producer specialization.
                if isinstance(function, ast.arg):
                    self._ambiguous_names.add(function.arg)
                elif isinstance(function, ast.alias):
                    # Imported DSL helpers retain their existing resolution.
                    # Only establish whether the builtin used below is known.
                    if (function.asname or function.name.split('.')[0]) in ('getattr', '*'):
                        self._ambiguous_names.add('getattr')
                elif isinstance(function, ast.ClassDef) and function.name == 'getattr':
                    self._ambiguous_names.add('getattr')
                elif isinstance(function, (ast.Name, ast.Attribute)) and isinstance(function.ctx, ast.Store):
                    self._ambiguous_names.add(getattr(function, 'id', getattr(function, 'attr', '')))
                    if isinstance(function, ast.Attribute):
                        self._ambiguous_method_names.add(function.attr)
                if not isinstance(function, ast.FunctionDef):
                    continue
                if not any(
                    kind(d) in ("kernel", "func", "real_func", "pyfunc") for d in function.decorator_list
                ):
                    self._ambiguous_names.add(function.name)
                    self._ambiguous_method_names.add(function.name)
                    continue
                # A nested factory may capture a different value with the same name.
                parent = tree_parents.get(id(function))
                if parent is tree or isinstance(parent, ast.ClassDef) and tree_parents.get(id(parent)) is tree:
                    function_globals[id(function)] = numeric_finals
                names, ancestor = [function.name], function
                while (ancestor := tree_parents.get(id(ancestor))) is not None:
                    if isinstance(ancestor, ast.ClassDef):
                        names.insert(0, ancestor.name)
                identity = module + "." + ".".join(names)
                if len(names) > 1:
                    self._task_context_methods.add(identity)
                if id(function) in function_globals:
                    namespaces[id(function)] = namespace
                functions.append((identity, function, kind))
                # Kernels are roots, never callable from a device expression.
                # Keep their own use summaries, but do not attach a same-named
                # kernel's loops or SIMT operations to an unrelated helper.
                if not any(kind(d) == "kernel" for d in function.decorator_list):
                    self._names.setdefault(function.name, set()).add(identity)
        # This analysis does not rewrite syntax. The same function nodes and
        # parent relation serve local-use, call-graph and structural-use passes;
        # retain them only until this constructor finishes its classification.
        # Distinct nested definitions can share a qualified analysis name;
        # their lexical parent relations still belong to different AST nodes.
        function_syntax = {}
        indirect = {}
        for identity, function, kind in functions:
            nodes = [function]
            parents = {}
            for node in nodes:
                for child in ast.iter_child_nodes(node):
                    nodes.append(child)
                    parents[id(child)] = node
            function_syntax[id(function)] = nodes, parents
            self._syntax[identity] = function, parents, kind
            reads, stores, aliases = {}, {}, {}
            for node in nodes:
                if isinstance(node, ast.Name):
                    (reads if isinstance(node.ctx, ast.Load) else stores).setdefault(node.id, []).append(node)
            # Only immutable, dominating aliases are followed. Branch-local
            # assignments and rebinding retain the finite producer contract.
            parameters = (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)
            local = stores.keys() | {arg.arg for arg in parameters}
            namespace = namespaces.get(id(function), {})
            methods = receivers.get(identity, ())
            receiver = parameters[0].arg if parameters and methods else None
            for statement in nodes:
                if isinstance(statement, ast.Call):
                    target = self._qualified_call(statement.func, namespace, local, receiver, stores, methods)
                    if target is not None:
                        self._qualified_calls[id(statement)] = target
                if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                        and isinstance(statement.targets[0], ast.Name)
                        and isinstance(statement.value, ast.Call) and kind(statement.value.func) == 'static'):
                    name = statement.targets[0].id
                    # A local function value can hide a helper's member reads.
                    # Include possible targets at actual calls, even for aliases
                    # defined in loops, without assuming an exact binding.
                    if len(statement.value.args) == 1 and not statement.value.keywords:
                        expr = statement.value.args[0]
                        callee = getattr(expr, 'attr', getattr(expr, 'id', None))
                        if callee in self._names:
                            for read in reads.get(name, ()):
                                call = parents.get(id(read))
                                if isinstance(call, ast.Call) and call.func is read:
                                    indirect.setdefault(id(call), set()).add(callee)
                    if (parents.get(id(statement)) is function and len(stores.get(name, ())) == 1
                            and all(read.lineno > statement.end_lineno for read in reads.get(name, ()))):
                        aliases[id(statement)] = name
            if any(isinstance(node, (ast.FunctionDef, ast.Lambda)) and node is not function
                   for node in nodes):
                aliases.clear()
            self._local_values[id(function)] = reads, stores, aliases
            self._numeric_locals[id(function)] = self._numeric_assignments(
                function, parents, kind, stores, nodes=nodes, numeric_finals=function_globals.get(id(function), ()))
        # A call name qualifies only when every definition with that name in
        # the source closure is a proven inline schedule. Recursive/unresolved
        # groups never bootstrap themselves into this set.
        self.scalar_functions = set()
        while True:
            proven = {identity for identity, function, kind in functions
                      if any(kind(d) in ('func', 'real_func', 'pyfunc') for d in function.decorator_list)
                      and all(scalar_statement(statement, kind, self.scalar_functions, returns=True)
                              for statement in function.body)}
            names = {name for name, identities in self._names.items()
                     if name not in self._ambiguous_names and identities <= proven}
            if names <= self.scalar_functions:
                break
            self.scalar_functions.update(names)
        self.schedule_functions = {}
        while True:
            proven = {
                identity for identity, function, kind in functions
                if any(kind(d) in ("func", "pyfunc") for d in function.decorator_list)
                and uniform_range_statements(function.body, kind, self.schedule_functions, self.scalar_functions)
            }
            names = {name for name, identities in self._names.items()
                     if name not in self._ambiguous_names and identities <= proven}
            new_names = names - self.schedule_functions.keys()
            if not new_names:
                break
            for identity, function, kind in functions:
                if function.name in new_names and identity in self._names[function.name]:
                    parameters = schedule_value_parameters(function, kind)
                    self.schedule_functions.setdefault(function.name, parameters).intersection_update(parameters)
        # Propagate task requirements on qualified definitions, not on bare
        # spellings. Unknown dispatch still visits every possible helper.
        execution, tasks, callers = set(), set(), {}
        for identity, function, kind in functions:
            if any(kind(d) in ("kernel", "real_func") for d in function.decorator_list):
                continue
            for node in function_syntax[id(function)][0]:
                if isinstance(node, ast.Attribute) and node.attr in ("loop_config", "SharedArray", "simt"):
                    tasks.add(identity)
                    execution.add(identity)
                elif isinstance(node, (ast.For, ast.While)):
                    execution.add(identity)
                elif isinstance(node, ast.Call):
                    for target in self._call_targets(node):
                        callers.setdefault(target, set()).add(identity)
                    for alias in indirect.get(id(node), ()):
                        for target in self._names[alias]:
                            callers.setdefault(target, set()).add(identity)

        def propagate(required):
            pending = list(required)
            while pending:
                for caller in callers.get(pending.pop(), ()):
                    if caller not in required:
                        required.add(caller)
                        pending.append(caller)
            return {name.rsplit(".", 1)[-1] for name in required}

        self.execution_functions = propagate(execution)
        self.task_context_functions = propagate(tasks)
        self._execution = execution
        self._tasks = tasks
        self._indirect_tasks = {key for key, callees in indirect.items() if callees & self.task_context_functions}
        self._indirect_execution = {key for key, callees in indirect.items() if callees & self.execution_functions}
        member_uses = []
        for identity, function, kind in functions:
            nodes, parents = function_syntax[id(function)]
            uses = {False: {}, True: {}}
            attributes = []
            edges = set()
            parameters = (*function.args.posonlyargs, *function.args.args)
            receiver = parameters[0].arg if parameters and identity in self._task_context_methods else None
            self._parameters[identity] = tuple(arg.arg for arg in parameters)
            stable = {arg.arg for arg in (*parameters, *function.args.kwonlyargs)}
            for part in nodes:
                if isinstance(part, (ast.FunctionDef, ast.Lambda)) and part is not function:
                    stable.clear()
                    break
                if isinstance(part, (ast.Name, ast.Attribute)) and isinstance(part.ctx, (ast.Store, ast.Del)):
                    while isinstance(part, ast.Attribute):
                        part = part.value
                    if isinstance(part, ast.Name):
                        stable.discard(part.id)

            if receiver not in stable:
                receiver = None

            def source_path(expr):
                root = expr
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and root.id in stable:
                    return (root.id, *_receiver_path(expr, root.id))
                return None

            for node in nodes:
                if isinstance(node, ast.Call):
                    callee = getattr(node.func, "attr", getattr(node.func, "id", ""))
                    for target in indirect.get(id(node), ()):
                        edges.add((target, self._threaded(node, parents, kind), None, (), None))
                    qualified = self._qualified_calls.get(id(node))
                    if qualified or callee in self._names:
                        path = source_path(node.func.value) if isinstance(node.func, ast.Attribute) else None
                        forwarded = ()
                        if (path and not any(isinstance(arg, ast.Starred) for arg in node.args)
                                and all(kw.arg for kw in node.keywords)):
                            actual = [(i, arg) for i, arg in enumerate(node.args, 1)]
                            actual.extend((kw.arg, kw.value) for kw in node.keywords)
                            forwarded = tuple((slot, origin) for slot, arg in actual
                                              if (origin := source_path(arg)) is not None)
                        edges.add((callee, self._threaded(node, parents, kind), path, forwarded, qualified))
                    if (
                        isinstance(node.func, ast.Name)
                        and callee in ("getattr", "hasattr")
                        and len(node.args) >= 2
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                    ):
                        # Component lowering already resolves builtin getattr
                        # through the declared owner/record attribute path. A
                        # literal lookup with an inert default has the same
                        # numerical use as self.flag. Unknown reflection and
                        # shadowed builtins must not acquire that proof.
                        declared_read = (
                            callee == 'getattr' and callee not in self._ambiguous_names
                            and len(node.args) in (2, 3) and not node.keywords
                            and isinstance(node.args[0], (ast.Name, ast.Attribute))
                            and (len(node.args) == 2 or isinstance(node.args[2], ast.Constant))
                        )
                        for threaded, context in uses.items():
                            reasons = self._use(node, parents, kind, threaded) if declared_read else {'reflective_use'}
                            context.setdefault(node.args[1].value, set()).update(reasons)
                    elif (isinstance(node.func, ast.Name) and callee in ('getattr', 'hasattr')):
                        # Keep every possible match of a computed member name.
                        # A texture-table suffix does not make unrelated model
                        # layouts part of this query; an unknown name still
                        # retains the complete schema.
                        def member_pattern(value):
                            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                                return re.escape(value.value)
                            if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
                                return member_pattern(value.left) + member_pattern(value.right)
                            if isinstance(value, ast.JoinedStr):
                                return ''.join(member_pattern(part) for part in value.values)
                            return '.*'

                        declared_read = (callee == 'getattr' and callee not in self._ambiguous_names
                                         and len(node.args) in (2, 3) and not node.keywords
                                         and isinstance(node.args[0], (ast.Name, ast.Attribute))
                                         and (len(node.args) == 2 or isinstance(node.args[2], ast.Constant)))
                        pattern = member_pattern(node.args[1]) if declared_read else '.*'
                        key = '*' if pattern == '.*' else 'getattr:' + pattern
                        for threaded, context in uses.items():
                            reasons = self._use(node, parents, kind, threaded) if key != '*' else {'reflective_use'}
                            context.setdefault(key, set()).update(reasons)
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    if node.attr in dense_guards:
                        fields = _local_guard_fields(node, receiver, parents, kind)
                        for context in uses.values():
                            context.setdefault('guard_fields:' + node.attr, set()).update(fields)
                    attributes.append(node)
                    for context in uses.values():
                        context.setdefault(node.attr, set())
            tests = {n: _static_predicate(n.test, receiver) for n in nodes
                     if isinstance(n, ast.If) and isinstance(n.test, ast.Call) and kind(n.test.func) == "static"}
            if receiver and tests:
                indirect_reads = {name for name, reasons in uses[False].items() if reasons}
                guards = _static_read_guards(attributes, receiver, parents, tests, indirect_reads)
                if guards:
                    self._guarded_reads[identity] = guards
            self._functions[identity] = uses, edges
            member_uses.append((identity, function, kind, uses, attributes))

        # Record the complete call graph before classifying member uses. A
        # predicate projected for one local update captures both arms at all
        # uses, including reads hidden in helpers. An unrelated observer's
        # conditional storage, however, does not affect this entry.
        for identity, function, kind, uses, attributes in member_uses:
            nodes, parents = function_syntax[id(function)]
            if (dense.get(identity) and any(kind(d) == "kernel" for d in function.decorator_list)
                    and len(self._parameters[identity]) == 1 and not function.args.kwonlyargs
                    and not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef,
                                                  ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom))
                                and node is not function for node in nodes)):
                guarded = conditional.get(identity)
                names = self._collect_entry_uses(identity) if guarded else ()
                if not guarded or (guarded.isdisjoint(names)
                                   and not any(k == "*" or k.startswith("getattr:") for k in names)):
                    reads, stores, _ = self._local_values[id(function)]
                    self._dense_copies = _dense_local_copies(
                        function, self._parameters[identity][0], dense[identity], parents, kind, reads, stores)
            for node in attributes:
                for threaded, context in uses.items():
                    context[node.attr].update(self._use(node, parents, kind, threaded))
            self._dense_copies.clear()
            for name, reasons in uses[False].items():
                self.uses.setdefault(name, set()).update(reasons)

        # The structural-use analysis is complete. Its parent/read/write maps
        # hold millions of AST references in large packages and are never used
        # by classify()/project(). Only task-context refinement still needs the
        # syntax of helpers in that conservative call closure.
        self._local_values.clear()
        self._numeric_locals.clear()
        self._value_uses.clear()
        function_syntax.clear()
        self._syntax = {
            identity: (function, None, kind)
            for identity, (function, _, kind) in self._syntax.items()
            if identity in self._tasks
        }
        # Retain no module objects or syntax outside the refinable call graph.
        self._qualified_calls = {
            id(node): self._qualified_calls[id(node)] for function, _, _ in self._syntax.values()
            for node in ast.walk(function) if id(node) in self._qualified_calls
        }

    def _qualified_call(self, callee, namespace, local, receiver, stores, methods):
        """Resolve ordinary Python bindings without evaluating descriptors or Host expressions."""
        if isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name):
            if callee.value.id == receiver and receiver not in stores:
                targets = {table.get(callee.attr) for table in methods}
                if len(targets) == 1:
                    target = next(iter(targets))
                    if target in self._names.get(callee.attr, ()):
                        return target
                return None
        path = []
        while isinstance(callee, ast.Attribute):
            path.append(callee.attr)
            callee = callee.value
        if not isinstance(callee, ast.Name) or callee.id in local:
            return None
        value = namespace.get(callee.id)
        for name in reversed(path):
            if type(value) is not ModuleType:
                return None
            value = vars(value).get(name)
        if isinstance(value, FunctionType) and getattr(value, "_is_taichi_function", False):
            target = value.__module__ + "." + value.__qualname__
            if target in self._names.get(value.__name__, ()):
                return target
        return None

    def _call_targets(self, node):
        qualified = self._qualified_calls.get(id(node))
        if qualified:
            return (qualified,)
        name = getattr(node.func, "attr", getattr(node.func, "id", ""))
        return self._names.get(name, ())

    def release_entry(self, kernel):
        identity = kernel.func.__module__ + "." + kernel.func.__qualname__
        self._contexts = {key: value for key, value in self._contexts.items() if key[1] != identity}

    @staticmethod
    def _threaded(node, parents, kind):
        while (node := parents.get(id(node))) is not None:
            if isinstance(node, ast.For) and not (isinstance(node.iter, ast.Call) and kind(node.iter.func) == "static"):
                return True
            if isinstance(node, ast.FunctionDef) and any(kind(d) == "real_func" for d in node.decorator_list):
                return True
        return False

    def entry_uses(self, identity, owners=None):
        if not owners and identity in self._entry_uses:
            return self._entry_uses[identity]
        if identity not in self._functions:
            return self.uses
        result = self._collect_entry_uses(identity, owners)
        if not owners:
            self._entry_uses[identity] = result
        return result

    def _collect_entry_uses(self, identity, owners=None, *, guarded=None):
        # Bind only actual owner ports. Propagate paths, never user objects,
        # through a resolved method's positional or keyword arguments.
        initial = {}
        if owners:
            names = self._parameters[identity]
            if () in owners and names:
                initial[names[0]] = ()
            else:
                initial = {path[0][5:]: path for path in owners
                           if len(path) == 1 and path[0].startswith('_arg_')}
        pending, visited, result = [(identity, False, tuple(initial.items()))], set(), {}
        while pending:
            state = pending.pop()
            if state in visited:
                continue
            visited.add(state)
            key, threaded, paths = state
            bound = dict(paths)

            def resolve(relative):
                if relative and relative[0] in bound:
                    return bound[relative[0]] + relative[1:]
                return None

            contexts, edges = self._functions[key]
            proofs = None
            if guarded is not None and key in self._guarded_reads:
                # Do not transfer a lexical proof to a different receiver.
                if bound.get(self._parameters[key][0]) == ():
                    proofs = self._guarded_reads[key]
            for name, reasons in contexts[threaded].items():
                if guarded is not None:
                    proof = proofs and proofs.get(name)
                    if name not in result and proof:
                        guarded[name] = proof
                    elif guarded.get(name) != proof:
                        guarded.pop(name, None)
                result.setdefault(name, set()).update(reasons)
            for callee, local, relative, forwarded, qualified in edges:
                path = resolve(relative)
                if path is not None:
                    target = self._method_implementations.get(owners.get(path), {}).get(callee)
                    if target in self._names.get(callee, ()) and self._parameters[target]:
                        names = self._parameters[target]
                        inputs = [(names[0], path)]
                        for slot, origin in forwarded:
                            argument = resolve(origin)
                            if argument is not None and argument in owners:
                                if isinstance(slot, int):
                                    if slot >= len(names):
                                        continue
                                    slot = names[slot]
                                inputs.append((slot, argument))
                        pending.append((target, threaded or local, tuple(inputs)))
                        continue
                # Unknown dispatch cannot transfer the caller's binding proof
                # to another function's first argument.
                targets = (qualified,) if qualified else self._names[callee]
                pending.extend((target, threaded or local, ()) for target in targets)
        return result

    def requires_task_context(self, source, args):
        """Keep task-local operations inline unless template facts exclude them.

        This refines only the existing conservative call graph. No owner
        attributes, runtime values or arbitrary Python expressions are evaluated.
        """
        from taichi_forge.types.annotations import template

        if source.func.__name__ not in self.task_context_functions:
            return False
        identity = source.func.__module__ + '.' + source.func.__qualname__
        bindings = {arg.name: value for arg, value in zip(source.arguments, args)
                    if isinstance(arg.annotation, template) and type(value) is bool}
        return self._function_task_context(identity, bindings, set())

    def _function_task_context(self, identity, bindings, active):
        if identity not in self._syntax:
            return identity not in self._functions
        key = identity, tuple(sorted(bindings.items()))
        if key in active:
            return True
        if key in self._task_context_cache:
            return self._task_context_cache[key]
        function, _, kind = self._syntax[identity]
        # Rebinding or nested scopes can invalidate a parameter's lexical fact.
        if any(isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not function for n in ast.walk(function)):
            return True
        assigned = {n.id for n in ast.walk(function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        bindings = {name: value for name, value in bindings.items() if name not in assigned}

        def literal(node):
            if isinstance(node, ast.Constant) and type(node.value) is bool:
                return node.value
            if isinstance(node, ast.Name):
                return bindings.get(node.id)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                value = literal(node.operand)
                return None if value is None else not value
            return None

        def call_context(node, target):
            callee, _, resolve = self._syntax[target]
            parameters = [*callee.args.posonlyargs, *callee.args.args]
            if callee.args.vararg or callee.args.kwarg or callee.args.kwonlyargs:
                return True
            if any(isinstance(arg, ast.Starred) for arg in node.args) or any(k.arg is None for k in node.keywords):
                return True
            names = [arg.arg for arg in parameters]
            positional = list(node.args)
            if isinstance(node.func, ast.Attribute) and target in self._task_context_methods:
                if not names or names[0] not in ('self', 'cls'):
                    return True
                positional.insert(0, node.func.value)
            if len(positional) > len(names) or any(k.arg not in names for k in node.keywords):
                return True
            # Defaults belong to the callee's definition scope, not the caller's
            # template bindings. Only literal booleans have a scope-free value.
            defaults = [n if isinstance(n, ast.Constant) and type(n.value) is bool
                        else ast.Constant(value=None) for n in callee.args.defaults]
            values = dict(zip(names[len(names)-len(defaults):], defaults))
            values.update(zip(names, positional))
            values.update((k.arg, k.value) for k in node.keywords)
            fixed = {}
            for parameter in parameters:
                annotation = parameter.annotation
                if (isinstance(annotation, ast.Call) and resolve(annotation.func) == 'template'
                        and parameter.arg in values):
                    value = literal(values[parameter.arg])
                    if value is not None:
                        fixed[parameter.arg] = value
            return self._function_task_context(target, fixed, active | {key})

        def visit(node):
            if isinstance(node, ast.Attribute) and node.attr in ('loop_config', 'SharedArray', 'simt'):
                return True
            if isinstance(node, ast.If):
                test = node.test
                if (isinstance(test, ast.Call) and kind(test.func) == 'static'
                        and len(test.args) == 1 and not test.keywords):
                    value = literal(test.args[0])
                    if value is not None:
                        return any(visit(child) for child in (node.body if value else node.orelse))
            if isinstance(node, ast.Call):
                if id(node) in self._indirect_tasks:
                    return True
                name = getattr(node.func, 'attr', getattr(node.func, 'id', ''))
                targets = self._tasks.intersection(self._call_targets(node))
                if targets and ((id(node) not in self._qualified_calls and name in self._ambiguous_names)
                                or any(call_context(node, target) for target in targets)):
                    return True
            return any(visit(child) for child in ast.iter_child_nodes(node))

        result = any(visit(statement) for statement in function.body)
        self._task_context_cache[key] = result
        return result

    @staticmethod
    def _numeric_assignments(function, parents, kind, stores, *, nodes=None, numeric_finals=()):
        """Locals already materialized as DSL values, never Python aliases."""
        parameters = {arg.arg for arg in (*function.args.posonlyargs, *function.args.args,
                                         *function.args.kwonlyargs)}
        if function.args.vararg:
            parameters.add(function.args.vararg.arg)
        if function.args.kwarg:
            parameters.add(function.args.kwarg.arg)
        if any(isinstance(part, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal))
               or isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef))
               and part is not function for part in (ast.walk(function) if nodes is None else nodes)):
            return {}
        result = {}
        for statement in function.body:
            if not (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)):
                continue
            name, value = statement.targets[0].id, statement.value
            numeric = isinstance(value, ast.Constant) and type(value.value) in (bool, int, float)
            if isinstance(value, ast.Name) and value.id in numeric_finals:
                from ..sources.constants import locally_bound

                numeric = not locally_bound(function, value.id)
            if isinstance(value, ast.Call) and kind(value.func) == 'cast':
                cast_root = value.func
                while isinstance(cast_root, ast.Attribute):
                    cast_root = cast_root.value
                dtype = value.args[1] if len(value.args) == 2 and not value.keywords else (
                    value.keywords[0].value if len(value.args) == 1 and len(value.keywords) == 1
                    and value.keywords[0].arg == 'dtype' else None)
                # An explicit primitive cast materializes a DSL scalar just
                # like a literal initializer. Later `result = input` copies
                # its value; it does not select a Python resource/type alias.
                numeric = (isinstance(cast_root, ast.Name) and cast_root.id not in parameters | stores.keys()
                           and dtype is not None and kind(dtype) in (
                               'i8', 'i16', 'i32', 'i64', 'u8', 'u16', 'u32', 'u64', 'f16', 'f32', 'f64'))
            if isinstance(value, ast.Call) and not value.keywords:
                shape_count = ({'Vector': 1, 'Matrix': 2}.get(kind(value.func.value))
                               if isinstance(value.func, ast.Attribute) and value.func.attr == 'zero' else None)
                root = value.func
                while isinstance(root, ast.Attribute):
                    root = root.value
                if (kind(value.func) == 'Vector' and len(value.args) == 1
                        and isinstance(value.args[0], (ast.Tuple, ast.List)) and value.args[0].elts
                        and not any(isinstance(item, ast.Starred) for item in value.args[0].elts)
                        and isinstance(root, ast.Name) and root.id not in parameters | stores.keys()):
                    numeric = True
                if (shape_count is not None and len(value.args) == shape_count + 1
                        and isinstance(root, ast.Name) and root.id not in parameters | stores.keys()
                        and kind(value.args[0]) in ('i8', 'i16', 'i32', 'i64', 'u8', 'u16', 'u32', 'u64',
                                                    'f16', 'f32', 'f64')
                        and all(isinstance(arg, ast.Constant) and type(arg.value) is int and arg.value > 0
                                for arg in value.args[1:])):
                    numeric = True
            if not numeric or name in parameters:
                continue
            # Normal later assignments call the existing value's _assign; a
            # static assignment instead rebinds the Python symbol. Unknown
            # binding forms (loop targets, imports, deletion, annotations) do
            # not establish the same value identity.
            valid = True
            for store in stores.get(name, ()):
                parent = parents.get(id(store))
                if ((store.lineno, store.col_offset) < (statement.lineno, statement.col_offset)
                        or not isinstance(parent, (ast.Assign, ast.AugAssign))
                        or isinstance(parent, ast.Assign)
                        and isinstance(parent.value, ast.Call) and kind(parent.value.func) == 'static'):
                    valid = False
                    break
            if valid:
                result[name] = statement.lineno
        return result

    @staticmethod
    def _value_branch(node, parents, kind):
        """A typed result or matching arithmetic operands can share a result slot."""
        function = parents.get(id(node))
        if not (isinstance(function, ast.FunctionDef) and isinstance(node.test, ast.Call)
                and kind(node.test.func) == 'static'):
            return None
        branch = terminal_value_branch(node, function.body)
        if branch is None:
            return None
        if function.returns is not None:
            from ..sources.types import qualified_kind

            dtype = qualified_kind(function.returns, kind) or ''
            if dtype in ('i8', 'i16', 'i32', 'i64', 'u8', 'u16', 'u32', 'u64', 'f16', 'f32', 'f64') or (
                    re.fullmatch(r'math\.[iud]?vec[234]', dtype)):
                return branch
            return None

        # Untyped arithmetic on the same operands has the same promotion
        # rules on both paths. Do not merge distinct Python objects or infer
        # types from unrelated calls, division or unbound template values.
        def operands(arm):
            if len(arm) != 1 or not isinstance(arm[0].value, ast.BinOp):
                return None
            result = set()
            for part in ast.walk(arm[0].value):
                if isinstance(part, ast.Name):
                    result.add(part.id)
                elif isinstance(part, ast.Constant) and type(part.value) in (float, int):
                    result.add(type(part.value))
                elif not isinstance(part, (ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Load)):
                    return None
            values = {arg.arg for arg in (*function.args.posonlyargs, *function.args.args)
                      if arg.annotation is None or kind(arg.annotation) != 'template'}
            names = {key for key in result if isinstance(key, str)}
            return result if names and names <= values else None

        left = operands(branch.body)
        return branch if left and left == operands(branch.orelse) else None

    def _structural(self, node, kind, parents, *, terminal=None):
        # These operations define types, Python objects, or execution structure.
        # Their branch alternatives cannot be represented by a scalar IR phi.
        fixed_cast_types = set()
        fixed_tensor_values = set()
        branch = terminal or parents.get(id(node))
        statements = ()
        if isinstance(branch, ast.If):
            statements = branch.body if node in branch.body else branch.orelse
        function = node
        while function is not None and not isinstance(function, ast.FunctionDef):
            function = parents.get(id(function))
        reads = self._local_values.get(id(function), ({}, {}, {}))[0]
        numeric = self._numeric_locals.get(id(function), {})
        for part in ast.walk(node):
            if isinstance(part, ast.Call) and not part.keywords:
                # Fixed-shape vector/matrix construction creates a numerical
                # value, not a new resource or a producer-selected type.
                # Model-sized and conditional-dtype tensors keep their old rule.
                constructor = part.func
                tensor_kind = kind(constructor)
                assignment = parents.get(id(part))
                local_value = not isinstance(assignment, ast.Assign) or (
                    all(isinstance(target, ast.Name) for target in assignment.targets)
                    and all(id(target) in self._dense_copies
                            or numeric.get(target.id, assignment.lineno) < assignment.lineno
                            or all(_in_arm(read, statements, parents) for read in reads.get(target.id, ()))
                            for target in assignment.targets))
                if (not local_value and isinstance(assignment, ast.Assign) and isinstance(branch, ast.If)
                        and id(function) in self._local_values):
                    # A fresh loop-local vector cannot escape its lexical scope.
                    # A later sibling loop may independently reuse the same name.
                    parent = parents.get(id(assignment))
                    if isinstance(parent, (ast.For, ast.While)) and _in_arm(parent, statements, parents):
                        stores = self._local_values[id(function)][1]
                        parameters = {arg.arg for arg in (*function.args.posonlyargs, *function.args.args,
                                                          *function.args.kwonlyargs)}
                        local_value = all(isinstance(target, ast.Name) and target.id not in parameters
                                          and all(store is target or store.lineno > assignment.lineno
                                                  for store in stores[target.id])
                                          for target in assignment.targets)
                literal = len(part.args) == 1 and isinstance(part.args[0], (ast.List, ast.Tuple))
                if local_value and literal and tensor_kind in ('Vector', 'Matrix'):
                    elements = part.args[0].elts
                    rectangular = tensor_kind == 'Vector' or (
                        elements and all(isinstance(row, (ast.List, ast.Tuple)) for row in elements)
                        and len({len(row.elts) for row in elements}) == 1
                        and len(elements[0].elts) > 0)
                    if elements and rectangular:
                        fixed_tensor_values.add(id(constructor))
                if isinstance(constructor, ast.Attribute) and constructor.attr in ('zero', 'one'):
                    dimensions = {'Vector': 1, 'Matrix': 2}.get(kind(constructor.value))
                    if (local_value and dimensions is not None and len(part.args) == dimensions + 1
                            and kind(part.args[0]) in ('i8', 'i16', 'i32', 'i64', 'u8', 'u16', 'u32', 'u64',
                                                       'f16', 'f32', 'f64')
                            and all(isinstance(axis, ast.Constant) and type(axis.value) is int and axis.value > 0
                                    for axis in part.args[1:])):
                        fixed_tensor_values.add(id(constructor.value))
                        fixed_cast_types.add(id(part.args[0]))
            if isinstance(part, ast.Call) and kind(part.func) == 'cast':
                # A literal dtype operand of the normal numeric cast creates a
                # value, not a Python type/layout alternative. Keep conditional
                # dtype expressions and every other use under the usual proof.
                dtype = part.args[1] if len(part.args) == 2 else next(
                    (kw.value for kw in part.keywords if kw.arg == 'dtype'), None)
                if isinstance(dtype, (ast.Name, ast.Attribute)) and kind(dtype) in (
                        'i8', 'i16', 'i32', 'i64', 'u8', 'u16', 'u32', 'u64', 'f16', 'f32', 'f64'):
                    fixed_cast_types.add(id(dtype))
            # ast.walk visits the call before its dtype operand.
            if terminal and part is node and isinstance(part, ast.Return):
                continue
            if isinstance(part, (ast.Return, ast.Raise)):
                return True
            if isinstance(part, (ast.Break, ast.Continue)):
                # The ordinary DSL lowering already handles device loop
                # transfers under a runtime predicate. Check the actual
                # lexical target, not just whether some enclosing loop is
                # parallel: an inner static loop still requires producer
                # expansion and cannot accept a runtime break/continue.
                target = parents.get(id(part))
                while target is not None and not isinstance(target, (ast.For, ast.While, ast.FunctionDef)):
                    target = parents.get(id(target))
                if not isinstance(target, (ast.For, ast.While)) or (
                    isinstance(target, ast.For) and isinstance(target.iter, ast.Call)
                    and kind(target.iter.func) == 'static'
                ):
                    return True
            if isinstance(part, ast.Attribute) and (
                part.attr in ("loop_config", "SharedArray", "field", "ndarray")
                or part.attr in ("Vector", "Matrix") and id(part) not in fixed_tensor_values
                or (kind(part) or "").startswith("types.")
                or (kind(part) in ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f16", "f32", "f64")
                    and id(part) not in fixed_cast_types)
            ):
                return True
            if isinstance(part, ast.Assign) and any(isinstance(t, ast.Name) for t in part.targets):
                # Local Python aliases can select functions/resources/types.
                # Copying into an established DSL local is a value assignment,
                # however, and retains the ordinary _assign type/shape rules.
                if isinstance(part.value, (ast.Name, ast.Attribute, ast.Tuple, ast.List, ast.Dict)):
                    function = part
                    while function is not None and not isinstance(function, ast.FunctionDef):
                        function = parents.get(id(function))
                    numeric = self._numeric_locals.get(id(function), {})
                    # An arm-local value cannot select a Python alias for
                    # a continuation when both arms end in a value return.
                    if terminal and isinstance(part.value, ast.Name):
                        continue
                    if not (isinstance(part.value, ast.Name)
                            and all(isinstance(t, ast.Name) and (id(t) in self._dense_copies
                                    or numeric.get(t.id, part.lineno) < part.lineno)
                                    for t in part.targets)):
                        return True
        return False

    def _local_use(self, function, name, parents, kind, threaded, visiting):
        key = id(function), name, threaded
        if key in visiting:
            return {'recursive_value_use'}
        if key in self._value_uses:
            return self._value_uses[key]
        reads, stores, aliases = self._local_values[id(function)]
        if name in stores and name not in aliases.values():
            return {'rebound_value'}
        reasons = set()
        for read in reads.get(name, ()):
            reasons.update(self._use(read, parents, kind, threaded, visiting | {key}))
        result = reasons or {'unused_value'}
        # Recursive failures depend on the traversal stack, so never memoize
        # them as facts for an unrelated entry.
        if 'recursive_value_use' not in result:
            self._value_uses[key] = result
        return result

    def _argument_use(self, call, child, parents, kind, threaded, visiting):
        if (kind(call.func) == 'static_assert' and call.args and child is call.args[0]
                and _bound(child)):
            return {'prepare_condition'}
        # A cast materializes a DSL value even if its input is a static
        # option. The dtype remains a separate, structural operand.
        if (kind(call.func) == 'cast' and call.args and child is call.args[0]
                and isinstance(child, ast.Call) and kind(child.func) == 'static'
                and len(child.args) == 1 and isinstance(child.args[0], (ast.Name, ast.Attribute))):
            return {'prepare_condition'}
        name = helper_call_name(call)
        if isinstance(call.func, ast.Attribute):
            # A template receiver can be a declared owner parameter or one of
            # its children. Follow the same closed set of decorated methods as
            # self.method(), without treating module functions or local Python
            # aliases as methods (their positional ABI is different).
            name = None
            receiver = call.func.value
            while isinstance(receiver, ast.Attribute):
                receiver = receiver.value
            caller = call
            while caller is not None and not isinstance(caller, ast.FunctionDef):
                caller = parents.get(id(caller))
            parameters = (*caller.args.posonlyargs, *caller.args.args, *caller.args.kwonlyargs) if caller else ()
            candidates = self._names.get(call.func.attr, ())
            if (isinstance(receiver, ast.Name)
                    and receiver.id in {argument.arg for argument in parameters}
                    and receiver.id not in self._local_values[id(caller)][1]
                    and candidates and candidates <= self._task_context_methods
                    and call.func.attr not in self._ambiguous_method_names):
                name = call.func.attr
            # A local named 'value' cannot shadow owner.value(). Attribute
            # rebinding and unresolved Host methods still invalidate lookup.
            targets = self._names.get(name, ())
        else:
            targets = self._names.get(name, ()) if name not in self._ambiguous_names else ()
        qualified = self._qualified_calls.get(id(call))
        if qualified:
            targets = (qualified,)
        if not targets or any(isinstance(arg, ast.Starred) for arg in call.args):
            return {'unresolved_argument_use'}
        keyword = child.arg if isinstance(child, ast.keyword) else None
        if keyword is None and child not in call.args:
            return {'non_condition_use'}
        reasons = set()
        for identity in targets:
            function, target_parents, target_kind = self._syntax[identity]
            parameters = function.args.posonlyargs + function.args.args
            if function.args.vararg or function.args.kwarg:
                return {'unresolved_argument_use'}
            if keyword is not None:
                names = {arg.arg for arg in parameters + function.args.kwonlyargs}
                if keyword not in names:
                    return {'unresolved_argument_use'}
                name = keyword
            else:
                offset = int(identity in self._task_context_methods and isinstance(call.func, ast.Attribute))
                index = call.args.index(child) + offset
                if index >= len(parameters):
                    return {'unresolved_argument_use'}
                name = parameters[index].arg
            if name in self._local_values[id(function)][1]:
                return {'rebound_value'}
            reasons.update(self._local_use(function, name, target_parents, target_kind,
                                           threaded or self._threaded(call, parents, kind), visiting))
        return reasons

    def _use(self, node, parents, kind, outer_threaded=False, visiting=frozenset()):
        child = node
        while (parent := parents.get(id(child))) is not None:
            if isinstance(parent, (ast.If, ast.IfExp)) and child is parent.test:
                branches = parent.body + parent.orelse if isinstance(parent, ast.If) else (parent.body, parent.orelse)
                if uniform_range_schedule(parent, kind, self.schedule_functions, self.scalar_functions):
                    return {"prepare_condition"}
                terminal = self._value_branch(parent, parents, kind)
                if terminal is not None:
                    branches = terminal.body + terminal.orelse
                if any(self._structural(branch, kind, parents, terminal=terminal)
                       for branch in branches):
                    return {"structural_branch"}
                threaded = outer_threaded or self._threaded(parent, parents, kind)
                if not threaded and any(
                    isinstance(part, (ast.For, ast.While))
                    or isinstance(part, ast.Call)
                    and (id(part) in self._indirect_execution
                         or not self._execution.isdisjoint(self._call_targets(part)))
                    for branch in branches
                    for part in ast.walk(branch)
                ):
                    return {"parallel_structure"}
                # A scalar conditional used to construct a type/block still
                # belongs to the producer, even when its two leaves are ints.
                outer = parent
                while (outer := parents.get(id(outer))) is not None and not isinstance(outer, ast.stmt):
                    if isinstance(outer, ast.Call) and kind(outer.func) != "static":
                        return {"structural_expression"}
                return {"prepare_condition"}
            if isinstance(parent, (ast.BoolOp, ast.UnaryOp, ast.Compare, ast.BinOp)):
                child = parent
                continue
            if isinstance(parent, ast.Call) and kind(parent.func) == "static":
                child = parent
                continue
            if isinstance(parent, ast.keyword):
                child = parent
                continue
            if isinstance(parent, ast.Call):
                return self._argument_use(parent, child, parents, kind, outer_threaded, visiting)
            if isinstance(parent, ast.Assign):
                function = parent
                while function is not None and not isinstance(function, ast.FunctionDef):
                    function = parents.get(id(function))
                if function is not None:
                    alias = self._local_values[id(function)][2].get(id(parent))
                    if alias is not None:
                        return self._local_use(function, alias, parents, kind, outer_threaded, visiting)
            return {"non_condition_use"}
        return {"non_condition_use"}

    def schema_uses(self, paths, identity=None, *, owners=None, guarded=None):
        if guarded is not None:
            uses = self._collect_entry_uses(identity, owners, guarded=guarded)
        else:
            uses = self.entry_uses(identity, owners) if identity else self.uses
        patterns = [(re.compile(key[len('getattr:'):], re.DOTALL), reasons)
                    for key, reasons in uses.items() if key.startswith('getattr:')]
        if not patterns and '*' not in uses:
            return uses
        uses = {key: set(reasons) for key, reasons in uses.items()}
        for name in {path[-1] for path in paths.values()}:
            if '*' in uses:
                uses.setdefault(name, set()).add('reflective_use')
            for pattern, reasons in patterns:
                if pattern.fullmatch(name):
                    uses.setdefault(name, set()).update(reasons)
        return uses

    def classify(self, schema, paths, identity=None, *, uses=None):
        """Read-only facts; useful before allocating a producer witness."""
        from ..owners.optional import guards_caller_storage

        from ..resources.resource_slice import static_choice_clauses

        protected = set()
        for name, item in schema.items():
            # A conditional leaf can be read only on its presence path.
            # Deferring one operand would capture both arms before this
            # build can prove which resource accesses are reachable.
            for guards, _ in static_choice_clauses(item):
                if any(schema.get(key, {}).get("conditions") for key, _ in guards):
                    protected.add(name)
                    protected.update(key for key, _ in guards)
            for key in ("conditions", "choice_guards", "shape_guards", "dtype_guards", "source_guards"):
                protected.update(item.get(key, {}))
            for key in ("shape_policy", "dtype_policy", "source_policy"):
                if key in item:
                    protected.add(item[key]["condition"])
            for choice in item.get("owner_alternatives", ()):
                protected.update(choice.get("conditions", {}))
        facts = {}
        uses = self.schema_uses(paths, identity) if uses is None else uses
        for name, item in schema.items():
            if item["kind"] != "static" or item.get("dynamic_storage_condition"):
                continue
            choices = item["choices"]
            path = paths[name]
            reasons = uses.get(path[-1], {"unproven_use"})
            if len(choices) == 1:
                # A frozen capability has no combination cost. Keeping it at
                # build time also keeps unsupported/dead branches unreachable;
                # turning it into a runtime value would capture both arms.
                reason = "single_choice"
            elif name in protected or guards_caller_storage(schema, name, uses):
                reason = "resource_or_layout"
            elif not all(v[0] in ("bool", "int") and -(2**31) <= v[1] < 2**31 for v in choices):
                reason = "type_or_non_i32_value"
            elif reasons != {"prepare_condition"}:
                reason = ",".join(sorted(reasons - {"prepare_condition"}))
            else:
                # Being inside a statically selected optional owner does not
                # make a scalar control that owner's layout. Its enclosing
                # presence guards remain captured and checked before binding;
                # only this proven numerical predicate moves to preparation.
                reason = "prepare_condition"
            facts[name] = reason
        return facts

    def project(self, environment, schema, kernel, *, query_paths=None, owner_type=None):
        from taichi_forge._lib import core
        from taichi_forge.lang import impl
        from taichi_forge.types.ray_type import AccelerationStructureType
        from taichi_forge.types.texture_type import TextureType, RWTextureType

        # Portable capture records the resource ABI; prepare supplies the
        # device. Its host Program need not support the consumer's images.
        projects_sampled_resources = self._portable or impl.current_cfg().arch == core.vulkan
        if any(isinstance(arg.annotation, RWTextureType)
               or isinstance(arg.annotation, (TextureType, AccelerationStructureType)) and not projects_sampled_resources
               for arg in kernel.arguments):
            return environment, schema, {}
        identity = kernel.func.__module__ + "." + kernel.func.__qualname__
        # Retain the environment identity for this build. An integer id alone
        # could be recycled while visiting another owner's layout alternatives.
        # Capture establishes this entry's projection for the selected witness.
        # Manifest assembly reuses it, including the exact query readset, rather
        # than resolving the same owner graph once per emitted code variant.
        key = environment, identity, owner_type
        cached = self._contexts.get(key)
        if cached is not None:
            return cached
        from taichi_forge.types import primitive_types
        from taichi_forge.aot._component import RuntimeValue

        owners = None
        method = self._method_implementations.get(owner_type, {}).get(kernel.func.__name__)
        if method == identity or any(item['kind'] == 'owner_input' for item in schema.values()):
            # construct() has already selected this environment's declared
            # child implementations, including conditional and borrowed ones.
            owners = {tuple(environment._paths[name]): item['owner_type'] for name, item in schema.items()
                      if item['kind'] in ('owner', 'owner_input') and name in environment._paths}
            if method == identity:
                owners[()] = owner_type
        guarded = {} if method == identity and self._guarded_reads and identity in self._functions else None
        uses = self.schema_uses(environment._paths, identity, owners=owners, guarded=guarded)
        facts = self.classify(schema, environment._paths, identity, uses=uses)
        updates, projected = {}, dict(schema)
        for name, reason in facts.items():
            if reason == "prepare_condition":
                updates[name] = RuntimeValue(primitive_types.i32, affects_plan=True)
                projected[name] = {**schema[name], "prepare_static": True}
        if guarded and updates and not any(name == "*" or name.startswith("getattr:") for name in uses):
            # Restrict this proof to ordinary root predicates. Neither owner
            # presence, layout nor the numerical specialization axis changes.
            direct = {name for name in updates if tuple(environment._paths[name]) == (name,)
                      and not schema[name].get("conditions") and not schema[name].get("input_conditions")}
            for name, proof in guarded.items():
                if name in direct and all(control in direct for control, _, _ in proof):
                    projected[name]["prepare_when"] = proof
        result = copy.copy(environment)
        if updates:
            result._set_declarations({**environment.declarations, **updates})
        from ..owners.optional import project_owned_records, project_query_groups, project_nested_query_records

        # Query input eligibility depends on this entry's numeric predicates.
        # Producer-only configuration must not force query presence variants.
        borrowed = any(item["kind"] == "owner_input" for item in schema.values())
        if borrowed:
            project_query_groups(result, projected, uses)
            project_owned_records(result, projected, borrowed=True, uses=uses)
        if borrowed or (self._portable and query_paths is not None):
            project_nested_query_records(result, projected, uses, query_paths=query_paths, local_fields=self._portable)
        result._source_edges = {name: item["source_policy"]["condition"] for name, item in projected.items()
                                if item.get("source_policy")}
        self._contexts[key] = result, projected, facts
        return result, projected, facts
