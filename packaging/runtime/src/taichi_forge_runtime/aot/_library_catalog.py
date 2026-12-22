"""The name table for indexed libraries follows the application's Python namespaces."""
from collections import Counter


def _module(tree, path):
    node = tree
    if path:
        for part in path.split("."):
            node = node.setdefault("modules", {}).setdefault(part, {})
    return node


def _families(selection):
    """Use declared input families. A generated spelling alone proves nothing."""
    families, parents = {}, {}
    for parent, rows in selection.get("input_families", {}).items():
        members = sorted({row["owner"] for row in rows})
        for index, member in enumerate(members):
            if member in parents:
                raise ValueError("Ambiguous input family owner")
            parents[member] = (parent, index)
        families[parent] = members
    return families, parents


def pack(base, definitions):
    """Intern source names, retaining the exact receiver of every binding."""
    tree = {}
    sources = set(base.get("sources", ())) | set(base["module_roots"])
    families, parents = _families(base)
    owners = set(base.get("owners", ()))
    for name in sorted(sources):
        _module(tree, name)
    classes = {}
    for owner in sorted((owners - parents.keys()) | families.keys()):
        module, _, name = owner.rpartition(".")
        node = classes[owner] = _module(tree, module).setdefault("classes", {}).setdefault(name, {})
        if families.get(owner):
            node["inputs"] = len(families[owner])

    locations = {}

    def locate(name):
        if name not in locations:
            parent, _, leaf = name.rpartition(".")
            # An indexed closure (e.g. a method returning several functions)
            # can have more than one path element below the owner.
            while parent and parent not in owners and parent not in sources:
                parent, _, tail = parent.rpartition(".")
                leaf = tail + "." + leaf
            declared, index = parents.get(parent, (parent, None))
            logical = declared + "." + leaf if declared else leaf
            locations[name] = logical, declared, leaf, index
        return locations[name]

    counts = Counter()
    for primary, variants in definitions.items():
        for _, row in variants.values():
            counts.update({locate(name)[0] for name in (primary, *row.get("definitions", ()))})
    numbers = {name: i for i, name in enumerate(sorted(counts))}
    links = {}
    for original, (name, parent, leaf, index) in sorted(locations.items()):
        number = numbers[name]
        links[original] = number if index is None else f"{number}:{index}"
        if parent in classes:
            bucket = classes[parent].setdefault("methods", {})
        elif parent in sources:
            bucket = _module(tree, parent).setdefault("functions", {})
        else:
            bucket, leaf = tree.setdefault("definitions", {}), name
        bucket[leaf] = dict(id=number, variants=counts[name])
    groups = {}
    for primary, variants in definitions.items():
        groups[str(links[primary])] = variants
        for _, row in variants.values():
            if "definitions" in row:
                row["definitions"] = [links[name] for name in row["definitions"]]
    return tree, groups


def inspect_catalog(tree):
    """Check the name-to-slot bijection without decoding the physical records."""
    names, scopes, variants = {}, {}, {}
    pending = [("", tree, False)]
    while pending:
        prefix, node, owner = pending.pop()
        allowed = {"methods", "inputs"} if owner else {"modules", "classes", "functions"}
        if not prefix:
            allowed.add("definitions")
        if not isinstance(node, dict) or set(node) - allowed:
            raise ValueError("Invalid catalog namespace")
        scopes[prefix, owner] = node
        for role, children in node.items():
            if role == "inputs":
                if type(children) is not int or children < 1:
                    raise ValueError("Invalid catalog input count")
                continue
            if not isinstance(children, dict):
                raise ValueError("Invalid catalog members")
            for leaf, value in children.items():
                if not leaf or ("." in leaf and role in ("modules", "classes")):
                    raise ValueError("Invalid catalog name")
                name = prefix + "." + leaf if prefix else leaf
                if role in ("modules", "classes"):
                    pending.append((name, value, role == "classes"))
                    continue
                if not isinstance(value, dict) or set(value) != {"id", "variants"}:
                    raise ValueError("Invalid catalog definition")
                slot, count = value["id"], value["variants"]
                if (type(slot) is not int or slot in names or name in variants
                        or type(count) is not int or count < 1):
                    raise ValueError("Invalid catalog binding")
                names[slot], variants[name] = name, count
    if set(names) != set(range(len(names))):
        raise ValueError("Invalid catalog slots")
    return names, scopes, variants


def unpack(catalog, groups, selection):
    names, scopes, expected = catalog
    inputs = {name: node["inputs"] for (name, owner), node in scopes.items() if owner and "inputs" in node}
    families = _families(selection())[0] if inputs else {}
    bound = {}
    for parent, count in inputs.items():
        if len(families.get(parent, ())) != count:
            raise ValueError("Catalog input count differs from selection")
        for leaf, item in scopes[parent, True].get("methods", {}).items():
            bound[item["id"]] = (families[parent], "." + leaf)

    def resolve(key):
        # Qualify a method slot only by an index in its own declared family.
        if type(key) not in (str, int):
            raise ValueError("Invalid catalog link")
        slot, sep, receiver = str(key).partition(":")
        for part in (slot, receiver) if sep else (slot,):
            if not part.isascii() or not part.isdecimal() or len(part) > 16 or str(int(part)) != part:
                raise ValueError("Invalid catalog slot")
        number = int(slot)
        if number not in names:
            raise ValueError("Unresolved catalog group")
        name = names[number]
        if not sep:
            return name, name
        if number not in bound or int(receiver) >= len(bound[number][0]):
            raise ValueError("Invalid catalog receiver")
        members, suffix = bound[number]
        return members[int(receiver)] + suffix, name

    result, counts = {}, Counter()
    for key, variants in groups.items():
        name, logical = resolve(key)
        if name in result or not isinstance(variants, dict) or not variants:
            raise ValueError("Unresolved catalog group")
        result[name] = variants
        for pair in variants.values():
            if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[1], dict):
                raise ValueError("Invalid definition link")
            row = pair[1]
            observed = {logical}
            if "definitions" in row:
                if not isinstance(row["definitions"], list):
                    raise ValueError("Invalid catalog reference")
                links = [resolve(link) for link in row["definitions"]]
                row["definitions"] = [concrete for concrete, _ in links]
                observed.update(alias for _, alias in links)
            counts.update(observed)
    if counts != expected:
        raise ValueError("Catalog coverage differs from definitions")
    return result


def check_coverage(catalog, definitions, selection):
    """Check source-level variant counts including shared concrete receivers."""
    _, scopes, expected = catalog
    if any(owner and "inputs" in node for (_, owner), node in scopes.items()):
        families, parents = _families(selection())
        for (name, owner), node in scopes.items():
            if owner and "inputs" in node and len(families.get(name, ())) != node["inputs"]:
                raise ValueError("Catalog input count differs from selection")
        logical = {}
        for name, variants in definitions.items():
            parent, _, suffix = name.rpartition(".")
            while parent and parent not in parents:
                parent, _, leaf = parent.rpartition(".")
                suffix = leaf + "." + suffix
            if parent:
                name = parents[parent][0] + "." + suffix
            logical.setdefault(name, set()).update(variants)
        definitions = logical
    if {key: len(value) for key, value in definitions.items()} != expected:
        raise ValueError("Catalog coverage differs from native entries")
