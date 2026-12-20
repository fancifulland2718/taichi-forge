"""Explore only static dependencies observed by the existing kernel compiler."""

from collections import deque
from types import SimpleNamespace

from taichi_forge_runtime._static_values import read_static_key, static_key
from ._package_records import read_member, write_member
from ._component import _DefinitionMissingResource
from ._package_types import producer_static


def family_domain(used, contexts):
    """Merge only axes that actually selected a published variant."""
    schema, paths = {}, {}
    for declarations, source_paths in contexts:
        for key in used:
            if key in source_paths:
                paths[key] = source_paths[key]
            if key not in declarations:
                continue
            item = declarations[key]
            previous = schema.get(key)
            if previous is not None and item["kind"] == previous["kind"] == "static":
                item = {
                    **item,
                    "choices": list({tuple(v): v for v in [*previous["choices"], *item["choices"]]}.values()),
                    "conditions": {flag: value for flag, value in previous.get("conditions", {}).items()
                                   if item.get("conditions", {}).get(flag) is value},
                }
            schema[key] = item
    return schema, paths


def _static_reference_aliases(schema, domains):
    """Canonical axes proven by normal owner references, including layout use."""
    paths = {tuple(item.get("path", (name,))): name for name, item in schema.items()}
    aliases = {}
    for reference, item in schema.items():
        if item["kind"] != "owner_input" or "reference_path" not in item:
            continue
        prefix = tuple(item.get("path", (reference,)))
        target = tuple(item["reference_path"])
        for path, name in paths.items():
            if name in domains and path[:len(prefix)] == prefix:
                canonical = paths.get((*target, *path[len(prefix):]))
                if canonical in domains and canonical != name:
                    if tuple(map(static_key, domains[name])) != tuple(map(static_key, domains[canonical])):
                        raise ValueError("Proven owner reference has inconsistent static domains")
                    aliases[name] = canonical
    for name in aliases:
        visited, canonical = {name}, aliases[name]
        while canonical in aliases:
            if canonical in visited:
                raise ValueError("Cyclic owner reference static paths")
            visited.add(canonical)
            canonical = aliases[canonical]
        aliases[name] = canonical
    return aliases


def _consumer_schema(schema):
    """Project direct input restrictions before Prepare can absorb the predicate."""
    from ._component import _capture_id

    changes = {}
    for reference, item in schema.items():
        if "owner_static_choices" not in item or "path" in item:
            continue
        for path, choices in item["owner_static_choices"].items():
            axis = _capture_id((reference, *path.split(".")))
            if axis in schema:
                changes[axis] = choices
    if not changes:
        return schema
    # Multiple paths may name one physical owner. Intersect on the
    # canonical path, then keep every proven alias on that same domain.
    domains = {n: tuple(map(read_static_key, item["choices"])) for n, item in schema.items()
               if item["kind"] == "static"}
    aliases = _static_reference_aliases(schema, domains)
    result = schema.copy()
    for axis, choices in changes.items():
        key = aliases.get(axis, axis)
        allowed = [v for v in result[key]["choices"] if tuple(v) in choices]
        if not allowed:
            raise ValueError(f"Conflicting owner_static choices for {key!r}")
        result[key] = {**result[key], "choices": allowed}
    for alias, key in aliases.items():
        if result[key] is not schema[key]:
            result[alias] = {**result[alias], "choices": result[key]["choices"]}
    return result


def _frontier_axes(schema, fixed):
    domains = {
        name: tuple(read_static_key(value) for value in item["choices"])
        for name, item in schema.items()
        if item["kind"] == "static" and not item.get("dynamic_storage_condition") and not item.get("prepare_static")
    }
    # Constants are fixed definition dependencies, not consumer configuration
    # axes. Include their one value in the existing coverage/guard machinery.
    domains.update(
        (name, (read_static_key(item["value"]),)) for name, item in schema.items() if item["kind"] == "constant"
    )
    aliases = _static_reference_aliases(schema, domains)
    # A reference to an owner does not invalidate the owner's own exclusions.
    # Do not project a child's rules back onto its parent, or treat an axis
    # fixed only through a reference as a free numerical choice.
    indirect = set(aliases)
    if fixed:
        indirect.update(target for name, target in aliases.items() if name in fixed and target not in fixed)
    return domains, aliases, indirect


def _nested_exclusions(schema, fixed, name, item):
    """A conditional declaration constrains only layouts proving its presence."""
    pairs = (((guard,), when, value) for guard, when, value in item.get("excluded_static_pairs", ()))
    for guards, when, value in (*pairs, *item.get("excluded_static_groups", ())):
        clause = (*((guard, when) for guard in guards), (name, value))
        # A nested owner's conditions can qualify both sides of the rule.
        # Keep all premises for layout discovery, including on a cache hit.
        premises = {p for n, _ in clause for p in schema.get(n, {}).get("conditions", {}).items()}
        if (premises and all(type(v) is bool and fixed.get(n) is v for n, v in premises)
                and all(n not in fixed or fixed[n] is v for n, v in clause)):
            yield (*sorted(premises), *clause)


def compile_static_variants(environment, entry, arguments, owner, schema, *, template_args=None, fixed=None,
                            on_compiled=None, rejected=None, validate_capture=None, query_paths=None, owner_type=None,
                            inherited_absences=None):
    """Cover a kernel's finite declaration domain without multiplying owners.

    A compiled contract covers every assignment of unread configuration values.
    Neighboring assignments vary only values read by that compilation. When a
    different branch reads another value, that compiler result extends coverage.
    No application constructor, Host recording or numerical execution is used.
    """
    original_schema = schema
    schema = _consumer_schema(schema)
    compilation = getattr(entry._primal, "_package_compilation", None)
    if compilation is not None and compilation.static_preparation is not None:
        environment, schema, facts = compilation.static_preparation.project(
            environment, schema, entry._primal, query_paths=query_paths, owner_type=owner_type)
        compilation.static_policies[entry._primal.func.__qualname__] = facts
    # The enclosing layout explorer owns fixed axes. A known guard can still
    # restrict an unfixed numerical choice within this layout. Give the outer
    # explorer the guard dependency even when the whole family is replayed.
    layout_pairs = set()
    nested = []
    axes = None
    if fixed and rejected is not None:
        layout_group = {}
        for name, item in schema.items():
            if item.get("excluded_static_pairs") or item.get("excluded_static_groups"):
                nested.extend(_nested_exclusions(schema, fixed, name, item))
            if name not in fixed and item["kind"] == "static" and not item.get("conditions"):
                layout_pairs.update((guard, when, name, value)
                                    for guard, when, value in item.get("excluded_static_pairs", ())
                                    if guard in fixed and fixed[guard] is when and not schema[guard].get("conditions"))
            # Report the layout dependencies before a possible cache hit.
            # Either side of a joint clause can be supplied by a layout.
            for guards, when, value in item.get("excluded_static_groups", ()):
                clause = (*((guard, when) for guard in guards), (name, value))
                if all(n not in fixed or fixed[n] is v for n, v in clause):
                    layout_group.update((n, static_key(v)) for n, v in clause if n in fixed)
        if nested:
            # Keep the single-entry replay fast path for unrelated schemas.
            axes = _frontier_axes(schema, fixed)
            domains, _, indirect = axes
            nested = [clause for clause in nested if all(
                n in domains and n not in indirect and any(choice is v for choice in domains[n])
                for n, v in clause
            )]
            for clause in nested:
                layout_group.update((n, static_key(v)) for n, v in clause if n in fixed)
        if layout_pairs:
            rejected.append({guard: static_key(when) for guard, when, _, _ in layout_pairs})
        if layout_group:
            rejected.append(layout_group)
    family_key = replay = None
    if compilation is not None and compilation.capture_cache is not None:
        compilation.capture_scope = (None if compilation.object_kernel is entry._primal else
                                     compilation.capture_cache.capture_scope(entry._primal, schema, environment))
        if compilation.portable and compilation.capture_scope is not None:
            compilation.entry_scopes[environment] = compilation.capture_scope
        if compilation.capture_scope is not None and not entry._primal._component_candidates:
            cache = compilation.capture_cache
            family_key = cache.family_key(compilation.capture_scope, fixed)
            if layout_pairs or nested:
                from taichi_forge.lang._build_cache import value_digest
                if layout_pairs:
                    family_key = value_digest((family_key, sorted(layout_pairs)))
                if nested:
                    family_key = value_digest((family_key, "conditional_exclusions", sorted(nested)))
            replay = cache.previous_family(family_key)
            if replay and len(replay) == 1 and not replay[0][0] and replay[0][1] is not None:
                _, symbol, digest = replay[0]
                replay = None
                code = environment._compile(entry, arguments, owner, template_args, cached_entry=(symbol, digest))
                if code is not None:
                    if validate_capture is not None:
                        validate_capture(code, owner, environment, schema)
                    if on_compiled is not None:
                        on_compiled(code)
                    cache.remember_single_entry(family_key, compilation, code)
                    cache.single_entry_hits += 1
                    return [code]
    domains, aliases, indirect = axes or _frontier_axes(schema, fixed)
    for name, value in (fixed or {}).items():
        name = aliases.get(name, name)
        item = schema.get(name, {})
        if item.get("kind") == "static" and (item.get("prepare_static") or item.get("dynamic_storage_condition")):
            # The outer selection still determines the witness layout. A
            # projected argument need not select a separate numerical body.
            if static_key(value) in map(tuple, item["choices"]):
                continue
        if name not in domains or static_key(value) not in tuple(static_key(v) for v in domains[name]):
            if (rejected is not None and name in domains and schema[name] is not original_schema[name]
                    and static_key(value) in map(tuple, original_schema[name].get("choices", ()))):
                rejected.append({name: static_key(value)})
                return []
            raise ValueError(f"Child implementation guard is outside the declared static domain: {name!r} = {value!r}")
        domains[name] = (value,)
    records = {
        name: read_member(owner, name, schema)
        for name, item in schema.items()
        if item["kind"] == "record" and item.get("optional") and not item.get("dynamic_input_record")
    }

    def export_capture(code):
        # These facts are complete after capture; validate before the backend
        # loads/compiles and seals a candidate that cannot be published.
        if not code.static.keys() <= domains.keys():
            raise ValueError("Kernel static dependencies are outside the declared package domain")
        if validate_capture is not None:
            validate_capture(code, owner, environment, schema)
        if on_compiled is not None:
            on_compiled(code)

    if not domains and not records:
        code = environment.compile(entry, *arguments, owner=owner, template_args=template_args)
        export_capture(code)
        if family_key is not None:
            cache.remember_single_entry(family_key, compilation, code)
        return [code]
    initial = {name: values[0] for name, values in domains.items()}
    initial.update((name, True) for name in records)

    for name, canonical in aliases.items():
        initial[name] = initial[canonical]
    defaults = {name: static_key(value) for name, value in initial.items()}
    previous = {name: read_member(owner, name, schema) for name in domains}
    # A neighbor differs from the default only at observed, canonical axes.
    # Do not copy and hash an owner's complete declaration for every edge.
    pending, scheduled, codes, covered = deque([{}]), {frozenset()}, [], []
    visits = [] if family_key is not None else None
    excluded = [(guard, when, key, value)
                for key in domains for guard, when, value in schema[key].get("excluded_static_pairs", ())
                if guard in domains and key not in indirect and guard not in indirect
                and (not fixed or (key not in fixed and guard not in fixed)
                     or (guard, when, key, value) in layout_pairs)
                and not schema[key].get("conditions") and not schema[guard].get("conditions")]
    groups = list(nested)
    for key in domains:
        for guards, when, value in schema[key].get("excluded_static_groups", ()):
            clause = tuple((n, when) for n in guards) + ((key, value),)
            if any(n not in domains or n in indirect or schema[n].get("conditions") for n, _ in clause):
                continue
            if all(v in domains[n] for n, v in clause):
                groups.append(clause)

    def schedule(delta, name, key):
        candidate = delta.copy()
        if key == defaults[name]:
            candidate.pop(name, None)
        else:
            candidate[name] = key
        identity = frozenset(candidate.items())
        if identity not in scheduled:
            scheduled.add(identity)
            pending.append(candidate)

    def select(delta):
        for name in domains:
            canonical = aliases.get(name, name)
            value = read_static_key(delta[canonical]) if canonical in delta else initial[name]
            write_member(owner, name, producer_static(value), schema)
        for name, value in records.items():
            present = read_static_key(delta.get(name, defaults[name]))
            write_member(owner, name, value if present else None, schema)

    def rejection_guards(missing):
        guards = dict(missing.static)
        # Sparse storage can be absent before there is a placement to capture.
        resource = schema.get(missing.name, {})
        layout = resource.get("storage_guards", {})
        for flag, expected in resource.get("conditions", {}).items():
            if flag in layout and layout[flag] is not expected:
                guards[flag] = static_key(layout[flag])
        return guards

    try:
        if replay:
            updated_visits = []
            rejected_visits = []
            for changes, symbol, digest in replay:
                select(changes)
                try:
                    code = environment._compile(entry, arguments, owner, template_args, cached_entry=(symbol, digest))
                except _DefinitionMissingResource as missing:
                    if symbol is not None:
                        raise
                    rejected_visits.append(rejection_guards(missing))
                    updated_visits.append((changes, None, missing.proof))
                else:
                    if code is None:
                        break
                    export_capture(code)
                    codes.append(code)
                    # Relocation can change the physical identity of a verified visit.
                    updated_visits.append((changes, compilation.symbol(code), code._package_capture_digest))
                for name, value in records.items():
                    write_member(owner, name, value, schema)
            else:
                if rejected is not None:
                    rejected.extend(rejected_visits)
                cache.remember_family(family_key, updated_visits)
                cache.entry_family_hits += 1
                return codes
            # The verified prefix remains in the build-local candidate index.
            # Resume discovery in canonical order, including new branches.
            codes.clear()
            for name, value in records.items():
                write_member(owner, name, value, schema)
        while pending:
            delta = pending.popleft()

            def selected_key(name):
                return delta.get(aliases.get(name, name), defaults[name])

            if excluded:
                conflict = next(((guard, when, name, value) for guard, when, name, value in excluded
                                 if selected_key(guard) == ("bool", when) and selected_key(name) == ("bool", value)), None)
                if conflict is not None:
                    guard, when, name, value = conflict
                    # Merely dropping this point can disconnect legal choices
                    # such as (False, False) and (True, True). Every admissible
                    # assignment differs on at least one end of this pair.
                    for axis, other in ((guard, not when), (name, not value)):
                        if other in domains[axis]:
                            schedule(delta, axis, static_key(other))
                    continue
            if groups:
                conflict = next((clause for clause in groups
                                 if all(selected_key(n) == ("bool", v) for n, v in clause)), None)
                if conflict is not None:
                    # Every legal neighbor must flip at least one literal.
                    for name, value in conflict:
                        if (not value) in domains[name]:
                            schedule(delta, name, static_key(not value))
                    continue
            if any(
                all(selected_key(name) == value for name, value in static.items())
                and all(selected_key(name) == static_key(value) for name, value in objects.items() if name in records)
                for static, objects in covered
            ):
                continue
            select(delta)
            discarded = False
            try:
                code = environment.compile(entry, *arguments, owner=owner, template_args=template_args)
            except _DefinitionMissingResource as missing:
                # Only an explicitly identified absent required resource makes a
                # selection inadmissible. Keep exploring dependencies reached
                # on that branch; all other compilation failures still abort.
                # Do not keep the traceback/capture/IR graph while visiting
                # neighboring selections. Only these facts affect coverage.
                if inherited_absences is not None:
                    # A concrete subclass may rule out a base method's storage
                    # altogether. Only a declared, fixed guard is proof here.
                    conditions = schema.get(missing.name, {}).get("conditions", {})
                    inherited_absences.append(any(
                        schema[flag]["kind"] == "static"
                        and all(tuple(v) != static_key(value) for v in schema[flag]["choices"])
                        for flag, value in conditions.items()
                    ))
                code = SimpleNamespace(static=dict(missing.static), objects=dict(missing.objects))
                if missing.proof is None:
                    visits = None
                elif visits is not None:
                    visits.append((delta, None, missing.proof))
                discarded = missing.materialized
                if rejected is not None:
                    # A layout fixed by the outer explorer may be inadmissible
                    # while another layout provides this required resource.
                    # Keep dependency facts only, never traceback/compiler state.
                    rejected.append(rejection_guards(missing))
            else:
                export_capture(code)
                codes.append(code)
                if visits is not None:
                    proof = getattr(code, "_package_capture_digest", None)
                    if proof is None:
                        visits = None
                    else:
                        visits.append((delta, compilation.symbol(code), proof))
            if discarded and compilation is not None:
                compilation.discard_capture(entry._primal)
            if not code.static.keys() <= domains.keys():
                raise ValueError("Kernel static dependencies are outside the declared package domain")
            # Missing required storage is also a proven branch result. Its
            # observed guards include the allocation/presence decision, so
            # unrelated choices cannot make that same prefix admissible.
            # Explore its read neighbors below once, but never export it.
            # Keep only guards, not an exception traceback and compiler state.
            covered.append((code.static, code.objects))
            # Forget unread values. They are unconstrained by this code, not a
            # second identity for it. A changed read value may expose a new path.
            reads = {aliases.get(name, name) for name in code.static}
            reads.update(name for name in code.objects if name in records)
            selected = {name: delta[name] for name in reads if name in delta}
            # This order determines the family table and its public symbol.
            # Make discovery independent of the worker's Python hash seed.
            for name in sorted(reads):
                for value in domains.get(name, (True, False)):
                    key = static_key(value)
                    if key != selected_key(name):
                        schedule(selected, name, key)
            # Restore namespaces before selecting any of their scalar leaves.
            for name, value in records.items():
                write_member(owner, name, value, schema)
    finally:
        for name, value in records.items():
            write_member(owner, name, value, schema)
        for name, value in previous.items():
            write_member(owner, name, value, schema)
    if not codes and rejected is None and not (inherited_absences and all(inherited_absences)):
        raise ValueError("Numerical entry has no admissible resource/configuration choice")
    # One accepted visit covered the entire effective domain, including any
    # fixed outer choices. For a family, every visit must have a restorable
    # outcome, including the absence and guards of any rejected resource.
    if codes and visits and len({symbol or digest for _, symbol, digest in visits}) == len(covered):
        cache.remember_family(family_key, visits)
    return codes


def compile_owner_variants(graph, identity, entry, arguments, *, template_args=None, on_compiled=None,
                           validate_capture=None, inherited_absences=None):
    """Explore child implementations only after an entry actually uses them.

    The parent class/instance and Host constructor remain single definitions.
    These temporary compiler witnesses describe local method/layout choices;
    they never become separately exported parent profiles or mutable state.
    """
    from ._package_owner_graph import owner_bindings
    from types import SimpleNamespace

    pending, scheduled, visited, emitted, results = deque([{}]), {()}, set(), set(), []

    def schedule(selection):
        key = tuple(sorted(selection.items()))
        if key not in scheduled:
            scheduled.add(key)
            pending.append(selection)

    while pending:
        selection = pending.popleft()
        owner, _, environment, schema = graph.context(identity, selection)
        aliases = _static_reference_aliases(schema, {
            name: tuple(read_static_key(value) for value in item["choices"])
            for name, item in schema.items() if item["kind"] == "static"
        })
        choices = {name: item for name, item in schema.items() if item.get("owner_alternatives")}
        shape_choices = {name: item for name, item in schema.items() if item.get("shape_policy")}
        dtype_choices = {name: item for name, item in schema.items() if item.get("dtype_policy")}
        source_choices = {name: item for name, item in schema.items() if item.get("source_policy")}
        storage_flags = {flag: value for item in schema.values() for flag, value in item.get("storage_guards", {}).items()}
        fixed = dict(storage_flags)
        for item in (*choices.values(), *shape_choices.values(), *dtype_choices.values(), *source_choices.values()):
            for name, value in {
                **item.get("choice_guards", {}),
                **item.get("shape_guards", {}),
                **item.get("dtype_guards", {}),
                **item.get("source_guards", {}),
            }.items():
                if name in fixed and fixed[name] is not value:
                    raise ValueError("Child implementation guards contradict one another")
                fixed[name] = value
        # An omitted layout choice already selected its declared default while
        # constructing this witness. Record that effective selection before
        # scheduling neighbors, so an explicit visit to the same default does
        # not compile the entire static domain again. Keep every independent
        # layout/child axis: nondefault combinations still need their own ABI.
        selection = {
            **selection,
            **{tuple(environment._paths[aliases.get(name, name)]): value for name, value in fixed.items()},
        }
        selected_key = tuple(sorted(selection.items()))
        if selected_key in visited:
            continue
        visited.add(selected_key)
        scheduled.add(selected_key)
        selected_entry = (
            SimpleNamespace(_primal=entry._primal, _kernel_owner=owner)
            if getattr(entry, "_kernel_owner", None) is not None
            else entry
        )
        rejected = []
        codes = compile_static_variants(
            environment,
            selected_entry,
            arguments,
            owner,
            schema,
            template_args=template_args(owner) if template_args else None,
            fixed=fixed,
            on_compiled=on_compiled,
            rejected=rejected,
            validate_capture=validate_capture,
            query_paths=graph.entry_query_paths(identity, entry._primal.func.__name__, schema, environment._paths),
            owner_type=identity,
            inherited_absences=inherited_absences,
        )
        dependencies = []
        for code in codes:
            from ._package_native_storage import selection as storage_selection

            observed_flags = set(storage_selection(schema, environment, code))
            observed_flags.update(storage_flags.keys() & code.static.keys())
            for flag in observed_flags:
                for value in (False, True):
                    schedule({**selection, tuple(environment._paths[aliases.get(flag, flag)]): value})
            bindings = owner_bindings(environment, schema, code.used)
            dependencies.append((code.used, code.static, bindings))
            # The existing compiler still decides physical code sharing. This
            # merely avoids emitting the same logical selection twice when a
            # branch did not visit the changed child.
            signature = (
                code.kernel,
                code.key,
                tuple(sorted(code.static.items())),
                tuple(sorted(code.objects.items())),
                tuple(sorted((name, item["owner_type"]) for name, item in bindings.items())),
            )
            if signature not in emitted:
                emitted.add(signature)
                results.append((code, owner, environment, schema))
        # Rejected branches participate in dependency discovery, but never
        # become exported code or admissible no-op entries. Explore only layout
        # guards actually read before encountering the missing resource.
        dependencies.extend(((), static, {}) for static in rejected)
        for static in rejected:
            for flag in storage_flags.keys() & static.keys():
                for value in (False, True):
                    schedule({**selection, tuple(environment._paths[aliases.get(flag, flag)]): value})
        for used, static, bindings in dependencies:
            for name, policy in (
                *((name, item["shape_policy"]) for name, item in shape_choices.items()),
                *((name, item["dtype_policy"]) for name, item in dtype_choices.items()),
                *((name, item["source_policy"]) for name, item in source_choices.items()),
            ):
                guard = policy["condition"]
                if name in used or guard in static:
                    for value in (False, True):
                        schedule({**selection, tuple(environment._paths[aliases.get(guard, guard)]): value})
            for name, item in choices.items():
                # A parent method can also read the same configuration without
                # touching the child. Its own static branches remain complete.
                if name not in bindings and not static.keys() & item.get("choice_guards", {}).keys():
                    continue
                for alternative in item["owner_alternatives"]:
                    guards = {
                        tuple(environment._paths[aliases.get(flag, flag)]): value
                        for flag, value in alternative.get("conditions", {}).items()
                        if flag not in item.get("conditions", {})
                    }
                    schedule({**selection, **guards})
    if not results and not (inherited_absences and all(inherited_absences)):
        raise ValueError("Numerical entry has no admissible resource/configuration choice")
    return results
