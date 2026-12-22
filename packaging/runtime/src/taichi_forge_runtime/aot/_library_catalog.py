"""The name table for indexed libraries follows the application's Python namespaces."""
from collections import Counter


def _module(tree, path):
    node = tree
    if path:
        for part in path.split("."):
            node = node.setdefault("modules", {}).setdefault(part, {})
    return node


def pack(base, definitions):
    """Store each application name once, even for multi-owner implementations."""
    tree = {}
    sources = set(base.get("sources", ())) | set(base["module_roots"])
    owners = set(base.get("owners", ()))
    for name in sorted(sources):
        _module(tree, name)
    classes = {}
    for owner in sorted(owners):
        module, _, name = owner.rpartition(".")
        classes[owner] = _module(tree, module).setdefault("classes", {}).setdefault(name, {})
    counts = Counter()
    for primary, variants in definitions.items():
        for _, row in variants.values():
            counts.update({primary, *row.get("definitions", ())})
    # Independent of worker visitation order and changing symbol hashes.
    numbers = {name: i for i, name in enumerate(sorted(counts))}
    groups = {}
    for primary, variants in definitions.items():
        groups[str(numbers[primary])] = variants
        for _, row in variants.values():
            if "definitions" in row:
                row["definitions"] = [numbers[name] for name in row["definitions"]]
    for name, number in numbers.items():
        parent, _, leaf = name.rpartition(".")
        if parent in classes:
            bucket = classes[parent].setdefault("methods", {})
        elif parent in sources:
            bucket = _module(tree, parent).setdefault("functions", {})
        else:
            # Generated identities may have no declared module or owner.
            bucket, leaf = tree.setdefault("definitions", {}), name
        bucket[leaf] = dict(id=number, variants=counts[name])
    return tree, groups


def inspect_catalog(tree):
    """Check the name-to-slot bijection without decoding the physical records."""
    names, scopes, variants = {}, {}, {}
    pending = [("", tree, False)]
    while pending:
        prefix, node, owner = pending.pop()
        allowed = {"methods"} if owner else {"modules", "classes", "functions"}
        if not prefix:
            allowed.add("definitions")
        if not isinstance(node, dict) or set(node) - allowed:
            raise ValueError("Invalid catalog namespace")
        scopes[prefix, owner] = node
        for role, children in node.items():
            if not isinstance(children, dict):
                raise ValueError("Invalid catalog members")
            for leaf, value in children.items():
                if not leaf or ("." in leaf and role != "definitions"):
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


def unpack(catalog, groups):
    names, _, expected = catalog
    result, counts = {}, Counter()
    for key, variants in groups.items():
        if not key.isascii() or not key.isdecimal() or len(key) > 16 or str(int(key)) != key:
            raise ValueError("Invalid definition group")
        name = names.get(int(key))
        if name is None or not isinstance(variants, dict) or not variants:
            raise ValueError("Unresolved catalog group")
        result[name] = variants
        for pair in variants.values():
            if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[1], dict):
                raise ValueError("Invalid definition link")
            row = pair[1]
            if "definitions" in row:
                links = row["definitions"]
                if not isinstance(links, list) or any(type(i) is not int or i not in names for i in links):
                    raise ValueError("Invalid catalog reference")
                row["definitions"] = [names[i] for i in links]
            counts.update({name, *row.get("definitions", ())})
    if counts != expected:
        raise ValueError("Catalog coverage differs from definitions")
    return result
