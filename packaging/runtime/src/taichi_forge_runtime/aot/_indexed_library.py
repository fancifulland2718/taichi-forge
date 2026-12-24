"""Read the indexed distribution of a unified or device library.

Storage identity is separate from numerical identity. Only the TCM can say
which implementation an entry or typed call uses.
"""
from copy import deepcopy
from functools import cached_property, lru_cache
import hashlib
import json
from pathlib import Path
import re
from ._archive import Archive, Budget, MAX_INPUT, read_bytes
import zlib

from ._component_storage import _unique_record_fields
from ._package_manifest import _EntryRecords

KIND = "forge_indexed_definition_library"
PARTS = {
    "host": ("files", "host_paths", "application_modules", "entry_module", "host_contexts",
             "jit_dependency_modules", "error_interfaces"),
    "resources": ("owners", "field_groups", "device_resources", "owner_templates",
                  "preparation_owners", "construction_owners", "declaration_factories"),
    "selection": ("entry_families", "entry_bindings", "function_entries", "closure_entries",
                  "input_families", "target_selections"),
    "provenance": ("sources", "source_versions", "dependencies", "discovery", "producer_only", "source_roots"),
    "rules": ("entry_contract_records",),
}
INTERFACE = ("arguments", "captures", "compile_options", "resource_effects")
SECTIONS = {*PARTS, "context", "definitions", "interfaces"}


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


SLOT_FIELDS = ("arguments", "captures")


class _SlotDigests(dict):
    """Share validation work across queries without hashing unused interfaces."""

    def __init__(self, slots):
        super().__init__()
        self.slots = slots

    def __missing__(self, index):
        self[index] = key = digest(encode(self.slots[index]))
        return key


def interface_key(row, identities):
    # Slot numbers are local to one table. Keep definition links stable
    # when introducing a slot ahead of an existing interface.
    identity = dict(row)
    for field in SLOT_FIELDS:
        if field in row:
            identity[field] = [identities[index] for index in row[field]]
    return digest(encode(identity))


def _private(field, value):
    # Equal positions must remain independently mutable even within a row.
    return [deepcopy(slot) for slot in value] if field in SLOT_FIELDS else deepcopy(value)


def _object(data):
    result = json.loads(data, object_pairs_hook=_unique_record_fields)
    if not isinstance(result, dict):
        raise ValueError("Expected a library object")
    return result


def _restore_provenance(base, section):
    # Runtime imports use local_roots. All other discovery facts can stay
    # compressed until an application explicitly asks for the full manifest.
    if set(section) - set(PARTS["provenance"]) or (set(section) - {"dependencies"}).intersection(base):
        raise ValueError("Misplaced provenance fields")
    details = section.get("dependencies", {})
    if "local_roots" in details or ("dependencies" in section and "dependencies" not in base):
        raise ValueError("Invalid provenance import boundary")
    base.update((k, v) for k, v in section.items() if k != "dependencies")
    if details:
        # Context can be cached by a reader shared by several projections.
        base["dependencies"] = {**base["dependencies"], **details}


def _validation_reader(records, *, check_only=False):
    """Decode complete named rules for the read-only package-open checks.

    Recognize only the separators emitted by _fragments. Each leaf is still
    parsed by the JSON decoder. Old or differently split recipes use the
    ordinary decoder, including its diagnostics for malformed contracts.

    When the loader needs only validation, cache success for each leaf
    without retaining the nested objects across the entire scan.
    """
    @lru_cache(maxsize=1024)
    def member(piece):
        row = json.loads("{" + piece + "}")
        if len(row) != 1:
            raise ValueError
        if not check_only:
            return next(iter(row.items()))

    @lru_cache(maxsize=1024)
    def item(piece):
        value = json.loads(piece)
        # Keys are parsed here too and must still pass the string check.
        if not check_only or type(value) is str:
            return value

    def decode(pieces):
        if len(pieces) < 2 or pieces[0] != "{" or pieces[-1] != "}":
            raise ValueError
        result = {}
        pos = 1
        end = len(pieces) - 1
        while pos < end:
            name = pieces[pos]
            if not name.endswith(":"):
                raise ValueError
            key = item(name[:-1])
            if type(key) is not str:
                raise ValueError
            pos += 1
            token = pieces[pos]
            pos += 1
            if token in ("{", "["):
                close = "}" if token == "{" else "]"
                stop = pieces.index(close, pos)
                group = pieces[pos:stop]
                if group and (len(group) % 2 == 0 or any(s != "," for s in group[1::2])):
                    raise ValueError
                leaves = group[::2]
                parse = member if token == "{" else item
                if check_only:
                    for leaf in leaves:
                        parse(leaf)
                else:
                    values = dict(map(parse, leaves)) if token == "{" else list(map(parse, leaves))
                pos = stop + 1
            else:
                values = item(token)
            if not check_only:
                result[key] = values
            if pos == end:
                return result
            if pieces[pos] != "," or pos + 1 >= end:
                raise ValueError
            pos += 1
        if pos != end:
            raise ValueError
        return result

    def read(index, expected):
        if expected is dict:
            try:
                result = decode(records.pieces(index))
                return None if check_only else result
            except (IndexError, ValueError):
                pass
        result = records.section(index, expected)
        return None if check_only else result

    return read


class _IndexedEntries(_EntryRecords):
    """Keep shared interfaces in read-only headers until a symbol is used."""

    def __init__(self, entries):
        if isinstance(entries, _EntryRecords):
            self.headers = entries.headers
            self._sections = entries._sections
            self._fragments, self._recipes = entries._fragments, entries._recipes
        else:
            self.headers = entries
            self._sections = ()
            self._fragments, self._recipes = [], []
        self._cache = {}

    @cached_property
    def _capture_slot(self):
        # A projection owns its slot cache. Never intern across packages.
        return lru_cache(maxsize=2048)(json.loads)

    def _binding_captures(self, index):
        # Logical bindings use _array_fragments. Resolve the read-only
        # header like a physical interface, with one reference per position.
        # __getitem__ detaches each position before exposing a live contract.
        pieces = self.pieces(index)
        if (len(pieces) >= 3 and len(pieces) % 2 == 1 and pieces[0] == "[" and pieces[-1] == "]"
                and all(piece == "," for piece in pieces[2:-1:2])):
            try:
                return [self._capture_slot(piece) for piece in pieces[1:-1:2]]
            except ValueError:
                pass  # Older recipes can split a single value across fragments.
        return super()._binding_captures(index)

    def validation_reader(self, *, check_only=False):
        return _validation_reader(self, check_only=check_only)

    def __getitem__(self, symbol):
        if symbol not in self._cache:
            entry = super().__getitem__(symbol)
            for key in INTERFACE:
                if key in entry:
                    entry[key] = _private(key, entry[key])
        return self._cache[symbol]


def _layouts(manifest, owner, contracts):
    """Follow layout checks for a caller-specified concrete owner schema.

    Dynamic or unknown owners leave an unresolved slot. The actual owner,
    optional-resource presence and admission are determined at prepare time.
    """
    owners = manifest["owners"]
    if owner not in owners:
        raise ValueError("Unknown layout owner")
    slots, groups, members = {}, {}, {}

    def layout_member(identity, member):
        if identity not in members:
            # Match the runtime field allocator. A borrowed leaf of a struct
            # uses its declared member ID, not the name of the outer field.
            index = members[identity] = {}
            for key, item in owners.get(identity, {}).items():
                for attr, identifier in item.get("member_ids", {key: key}).items():
                    index[identifier] = (key, attr, item) if identifier not in index else (None, None, None)
        return members[identity].get(member, (None, None, None))

    children = {}

    def provider_at(identity, path, offset, bindings):
        if identity not in children:
            index = children[identity] = {}
            for name, item in owners.get(identity, {}).items():
                if item["kind"] in ("owner", "owner_input"):
                    prefix = tuple(item.get("path", (name,)))
                    index[prefix] = item if prefix not in index else None

        depths = range(offset + 1, len(path) + 1)
        declared = children[identity]
        matches = [end for end in depths if path[offset:end] in declared]
        if not matches:
            # A method argument can supply an owner absent from the class
            # schema. Only a binding on this exact call path can identify it.
            for end in depths:
                if path[:end] in bindings:
                    return end, bindings[path[:end]]
            return None, None
        if len(matches) != 1:
            return None, None
        end, = matches
        item = declared[path[offset:end]]
        binding = bindings.get(path[:end], {})
        if item is None or binding is None:
            return None, None
        expected = binding.get("owner_type")
        if item.get("owner_alternatives"):
            choices = [choice for choice in item["owner_alternatives"] if choice["owner_type"] == expected]
            if len(choices) != 1:
                return None, None
            item = {**item, **choices[0]}
        elif expected is not None and item.get("owner_type") != expected:
            return None, None
        return end, item

    for symbol, entry in contracts.items():
        # Logical symbols sharing code can select different child contracts.
        bindings = {}
        for binding in (entry.get("admission") or {}).get("owner_bindings", {}).values():
            key = tuple(binding["path"])
            bindings[key] = binding if bindings.get(key, binding) == binding else None
        captures = slots[symbol] = []
        for spec in entry.get("captures", ()):
            identity = owner
            source = owners[owner].get(spec["name"])
            # Nested static values use their observation path and have no
            # separate allocation slot. Explicit layout overrides take priority.
            observed = spec.get("path") if source is None and "layout_member" not in spec else None
            path = tuple(observed[:-1] if observed else spec.get("layout_owner_path", ()))
            providers = []
            offset = 0
            while offset < len(path):
                offset, provider = provider_at(identity, path, offset, bindings)
                if provider is None:
                    identity = None
                    break
                providers.append(provider)
                identity = provider.get("owner_type")
            member = observed[-1] if observed else spec.get("layout_member", spec["name"])
            field, attribute, declaration = layout_member(identity, member)
            captures.append(dict(owner=identity, member=member, field=field, attribute=attribute,
                                 declaration=declaration, providers=providers,
                                 source=declaration if observed else source))
            group = (declaration or {}).get("field_group")
            if group in manifest.get("field_groups", {}):
                groups[group] = manifest["field_groups"][group]
    return slots, groups


class IndexedLibrary:
    """Read independent sections, or restore the full logical contract."""

    def __init__(self, directory, document=None):
        self.directory = Path(directory).resolve(strict=True)
        if document is None:
            document = _object(read_bytes(self.directory / "package.json"))
        if (document.get("kind") != KIND or type(document.get("version")) is not int
                or document["version"] not in (1, 2, 3, 4, 5, 6)
                or not isinstance(document.get("sections"), dict)
                or set(document["sections"]) != SECTIONS):
            raise ValueError("Unsupported indexed definition library")
        self.device = document["version"] == 6
        if self.device:
            targets = document.get("targets")
            caps = document.get("target_capabilities")
            if (not isinstance(targets, list) or len(targets) != 1 or not isinstance(targets[0], str)
                    or targets[0] == "unified-llvm" or not isinstance(caps, dict)
                    or list(caps) != targets or not isinstance(caps[targets[0]], list)):
                raise ValueError("Invalid indexed device target")
        self.document = document
        self._sections = {}
        self._budget = Budget()
        self._distribution = None
        if document["version"] == 5:
            from ._distribution import validate

            if "exports" in document:
                raise ValueError("Duplicate import boundary")
            self._distribution = validate(document.get("distribution"))
        elif "distribution" in document:
            raise ValueError("Unexpected distribution")

    @property
    def distribution(self):
        """The checked publication contract, independent of private module discovery."""
        if self._distribution is not None:
            from ._distribution import fingerprint

            if self.section("context").get("distribution_sha256") != fingerprint(self._distribution):
                raise ValueError("Changed distribution contract")
        return deepcopy(self._distribution)

    def _boundary(self, base, *, producer=False):
        if self._distribution is None:
            base["module_roots"] = self.document["exports"]
            return base
        from ._distribution import fingerprint, validate

        contract = self._distribution
        if (base.pop("distribution_sha256", None) != fingerprint(contract)
                or {"module_root", "entry_module", "module_roots", "distribution"}.intersection(base)):
            raise ValueError("Changed distribution contract")
        if "application_modules" in base:
            validate(contract, base)
        routes = contract["exports"]
        default = routes[contract["default"]]
        base.update(entry_module=default, module_root=default)
        if producer:
            # The build graph owns discovery. An import alias is never a
            # Python source module to pass to the compiler.
            starts = base.pop("source_roots", base["dependencies"]["roots"])
            if (not isinstance(starts, list) or not starts
                    or not set(starts) <= set(base["dependencies"]["roots"])):
                raise ValueError("Invalid discovery inputs")
            base["module_roots"] = starts
        elif contract["visibility"] == "application":
            base["module_roots"] = list(routes)
        else:
            base["distribution"] = deepcopy(contract)
            # The Host section records eligibility, independent of aliases.
            # Never redirect a published module to an unpackaged JIT helper.
            if "jit_dependency_modules" in base:
                public = set(routes.values())
                private = [name for name in base.pop("jit_dependency_modules") if name not in public]
                if private:
                    base["jit_dependency_modules"] = private
        return base

    def _read(self, name):
        key = self.document["sections"][name]
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid library object identifier")
        path = (self.directory / "objects" / (key + ".json.z")).resolve(strict=True)
        if self.directory not in path.parents:
            raise ValueError("Library object escapes package")
        data = read_bytes(path)
        if digest(data) != key:
            raise ValueError("Changed library section: " + name)
        return data

    @cached_property
    def _catalog(self):
        from ._library_catalog import inspect_catalog

        if self.document["version"] < 4:
            raise ValueError("Browsing requires an indexed version 4 library")
        path = (self.directory / "catalog.json").resolve(strict=True)
        if self.directory not in path.parents:
            raise ValueError("Catalog escapes package")
        data = read_bytes(path)
        if digest(data) != self.document.get("catalog_sha256"):
            raise ValueError("Changed library catalog")
        return inspect_catalog(_object(data))

    def index_files(self):
        """Physical inventory shared by ordinary export and independent delivery."""
        files = {"objects/" + key + ".json.z": key for key in self.document["sections"].values()}
        files["catalog.json"] = self.document["catalog_sha256"]
        return files

    def write_update(self, previous, destination):
        """Publish changes from a retained indexed directory to this release."""
        from ._library_delivery import write_update

        return write_update(previous, self.directory, destination)

    def apply_update(self, update, destination):
        """Install a trusted update based on this library at a fresh path."""
        from ._library_delivery import apply_update

        return apply_update(self.directory, update, destination)

    def browse(self, path=""):
        """List direct children and variant counts without opening code or contracts."""
        _, scopes, _ = self._catalog
        result = {}
        for owner in (False, True):
            node = scopes.get((path, owner))
            if node is None:
                continue
            if owner and "inputs" in node:
                result["inputs"] = node["inputs"]
            for role in (("methods",) if owner else ("modules", "classes", "functions")):
                children = node.get(role, {})
                result[role] = (sorted(children) if role in ("modules", "classes")
                                else {name: item["variants"] for name, item in children.items()})
        if not result:
            raise KeyError(path)
        if not path:
            # Listing reads only the descriptor and the checksummed source
            # catalog. Routing to Host also checks the context fingerprint.
            contract = deepcopy(self._distribution)
            if contract is None:
                result["exports"] = list(self.document["exports"])
            else:
                result["exports"] = list(contract["exports"])
                result["distribution"] = contract
            result["definitions"] = {name: item["variants"] for name, item in
                                     scopes["", False].get("definitions", {}).items()}
        return result

    def public_module(self, name):
        """Locate a public Host projection and its source scope without loading code."""
        base = self.discovery_manifest(self.document["targets"][0])
        contract = self._distribution
        if contract is None:
            raise ValueError("Public module lookup requires a distribution")
        routes = contract["exports"]
        source = routes[name]
        prefix = "host/" + source.replace(".", "/")
        candidates = [p for p in (prefix + ".py", prefix + "/__init__.py") if p in base["files"]]
        if len(candidates) != 1:
            raise ValueError("Expected one Host projection for " + source)
        path, = candidates
        return dict(distribution=contract["name"], source=source,
                    exports=[key for key, value in routes.items() if value == source],
                    host=base.get("host_paths", {}).get(path, path), sha256=base["files"][path],
                    scope=self.browse(source))

    def trace_public(self, module, member, target, *, owner=None, symbol=None):
        """Follow a declared kernel or method in a public Host module.

        An exported package is not a wildcard grant for private submodules.
        Use the catalog's exact declaration scope before selecting any code.
        This query does not interpret arbitrary Python re-exports or wrappers.
        """
        route = self.public_module(module)
        source, scope = route["source"], route["scope"]
        cls, _, method = member.partition(".")
        if member not in scope["functions"]:
            if cls not in scope["classes"] or method not in self.browse(source + "." + cls)["methods"]:
                raise KeyError((module, member))
            if owner is None and source + "." + cls in self.section("resources").get("owners", {}):
                owner = source + "." + cls
        definition = source + "." + member
        result = self.trace(definition, target, owner=owner, symbol=symbol)
        result.update(public=route, definition=definition,
                      storage=self.storage(definition, owner=owner, symbol=symbol))
        return result

    def section(self, name):
        if name not in self._sections:
            data = self._read(name)
            try:
                section = _object(self._budget.decompress(data))
                if name == "definitions" and self.document["version"] >= 4:
                    from ._library_catalog import unpack

                    section = unpack(self._catalog, section, lambda: self.section("selection"))
                self._sections[name] = section
            except zlib.error as error:
                raise ValueError("Invalid compressed library section: " + name) from error
        return self._sections[name]

    @cached_property
    def _symbols(self):
        rows = {}
        for definition, variants in self.section("definitions").items():
            if not isinstance(variants, dict):
                raise ValueError("Invalid definition variants")
            for symbol, pair in variants.items():
                if (symbol in rows or not isinstance(pair, list) or len(pair) != 2
                        or not isinstance(pair[0], str) or not isinstance(pair[1], dict)
                        or set(pair[1]).intersection(("definition", "symbol", *INTERFACE))):
                    raise ValueError("Invalid definition link")
                rows[symbol] = (definition, *pair)
        if "_native" in vars(self) and self._native.catalog is not None:
            self._native.catalog.check_definitions(rows)
        return rows

    @cached_property
    def _interfaces(self):
        data = self.section("interfaces")
        if self.document["version"] < 3:
            return data, None, None
        if (set(data) != {"slots", "rows"} or not isinstance(data["rows"], dict)
                or not isinstance(data["slots"], list) or not all(isinstance(v, dict) for v in data["slots"])):
            raise ValueError("Invalid interface slot table")
        slots = data["slots"]
        return data["rows"], slots, _SlotDigests(slots)

    def _entries(self, selected=None, *, shared=False):
        rows, slots, identities = self._interfaces
        keys = rows if selected is None else {self._symbols[symbol][1] for symbol in selected}
        interfaces = {}
        for key in keys:
            value = rows.get(key)
            if not isinstance(value, dict) or set(value) - set(INTERFACE):
                raise ValueError("Invalid entry interface")
            interface = interfaces[key] = value.copy()
            if slots is not None:
                for field in SLOT_FIELDS:
                    if field in value:
                        indices = value[field]
                        if not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < len(slots)
                                                                for i in indices):
                            raise ValueError("Invalid interface slot")
                        interface[field] = [slots[i] for i in indices]
                actual = interface_key(value, identities)
            else:
                actual = digest(encode(value))
            if actual != key:
                raise ValueError("Invalid entry interface")
        result = {}
        for symbol in self._symbols if selected is None else selected:
            definition, key, row = self._symbols[symbol]
            if key not in interfaces:
                raise ValueError("Invalid definition link")
            interface = interfaces[key]
            if not shared:
                interface = {field: _private(field, value) for field, value in interface.items()}
            result[symbol] = dict(row, symbol=symbol, definition=definition, **interface)
        return result

    def discovery_manifest(self, target):
        """Resolve the import boundary without opening device or admission records."""
        base = dict(self.section("context"))
        host = self.section("host")
        if (base.get("target") != (target if self.device else "unified-llvm") or target not in self.document["targets"]
                or set(host) - set(PARTS["host"]) or set(host).intersection(base)
                or "module_roots" in base or "frontend_target" in base):
            raise ValueError("Invalid indexed library import boundary")
        base.update(host, frontend_target=target)
        self._boundary(base)
        if "application_modules" not in base:
            # Single-root exports may describe public children only by source.
            base["sources"] = self.section("provenance").get("sources", {})
        return base

    def _select(self, base, target):
        from ._package_manifest import decode_manifest
        from ._unified_library import select_manifest

        if not self.device:
            return select_manifest(self.unified_header(base), target)
        target = "x64" if target == "cpu" else target
        if (target != base["target"] or [target] != self.document["targets"]
                or {"frontend_target", "portable_llvm", "target_capabilities"}.intersection(base)
                or "code.tcm" in base["files"]):
            raise ValueError("Package target differs from Runtime or has duplicate device policy")
        base["target_capabilities"] = self.document["target_capabilities"][target]
        base["files"] = {**base["files"], "code.tcm": self.document["tcm_sha256"]}
        return decode_manifest(base)

    def device_manifest(self):
        """Reconstruct a producer result, including the physical inventory."""
        from ._package_manifest import materialize_manifest

        if not self.device:
            raise ValueError("Expected a device package")
        manifest = self._select(self._base(runtime=False), self.document["targets"][0])
        manifest["files"].update(self.index_files())
        return materialize_manifest(manifest)

    def runtime_manifest(self, target):
        manifest = self._select(self._base(runtime=True), target)
        manifest["entries"] = _IndexedEntries(manifest["entries"])
        if isinstance(manifest.get("entry_bindings"), _EntryRecords):
            manifest["entry_bindings"] = _IndexedEntries(manifest["entry_bindings"])
        restore = None
        if self.document["version"] >= 2:
            # Verify at open and retain the checked bytes. A later package
            # replacement must not change an already loaded manifest.
            snapshot = self._read("provenance")
            inventory = self.index_files() if self.device else None

            def restore(base):
                _restore_provenance(base, _object(self._budget.decompress(snapshot)))
                if inventory:
                    base["files"].update(inventory)

        return manifest, restore

    def unified_document(self):
        return self.unified_header(self._base(runtime=False))

    def build_metadata(self):
        """Retrieve the source and dependency evidence for a new build."""
        base = dict(self.section("context"))
        if self.document["version"] == 1:
            base.update(self.section("provenance"))
        else:
            _restore_provenance(base, self.section("provenance"))
        return self._boundary(base, producer=True)

    def relink_manifest(self):
        """Keep retained slots shared while a private linker edits individual rows."""
        from ._package_manifest import decode_manifest

        if self.device:
            raise ValueError("Device libraries require the device producer")
        base = self._base(runtime=False, shared=True, producer=True)
        manifest = decode_manifest(base)
        manifest["entries"] = _IndexedEntries(manifest["entries"])
        return manifest

    def _base(self, *, runtime, shared=False, producer=False):
        base = dict(self.section("context"))
        for name, fields in PARTS.items():
            if name == "provenance" and self.document["version"] >= 2:
                if not runtime:
                    _restore_provenance(base, self.section(name))
                continue
            part = self.section(name)
            if set(part) - set(fields) or set(part).intersection(base):
                raise ValueError("Misplaced library fields: " + name)
            base.update(part)
        if "entries" in base or "module_roots" in base:
            raise ValueError("Duplicate library definitions or exports")
        if (runtime or shared) and base.get("entry_bindings") and "entry_contract_records" in base:
            # binding_header resolves compact capture recipes in place. Keep
            # that memo local to the projection that requested those slots.
            base["entry_bindings"] = {
                name: row.copy() if isinstance(row, dict) and type(row.get("captures")) is int else row
                for name, row in base["entry_bindings"].items()
            }
        self._boundary(base, producer=producer)
        base["entries"] = self._entries(shared=runtime or shared)
        return base

    def unified_header(self, base):
        if self.device:
            raise ValueError("Expected a unified library")
        return dict(kind="forge_unified_definition_library", version=2, base=base,
                    **{key: self.document[key] for key in ("targets", "target_capabilities", "tcm_sha256")})

    @cached_property
    def _names(self):
        # A single physical symbol can stand for several proven definitions.
        names = {}
        for symbol, (name, _, row) in self._symbols.items():
            for identity in (name, *row.get("definitions", ())):
                names.setdefault(identity, set()).add(symbol)
        return names

    @cached_property
    def _bindings(self):
        result = {}
        for key, binding in self.section("selection").get("entry_bindings", {}).items():
            result.setdefault(binding["code"], {})[key] = binding
        return result

    def storage(self, definition, *, owner=None, symbol=None):
        """Locate roots and active typed bodies, counting shared ZIP records once.

        Ranges include the local header and compressed payload, excluding the
        central directory. entry_locations instead addresses the uncompressed
        document within each entry_records block. These ranges cannot run alone.
        """
        variants = self.implementations(definition, owner=owner, symbol=symbol)
        native = self._native
        records, contracts, catalog = native.records, native.contracts, native.catalog
        needed = {row["unit"] for row in variants.values()}
        dependencies, unindexed = {}, []
        for name, row in variants.items():
            active = {call["original"]: call["selected"] for call in row["calls"]}
            original = native.imports.get(row["unit"])
            if original is None:
                # Older distributions can still describe individual typed
                # calls. Never infer a complete dependency set from them.
                unindexed.append(name)
                original = active
            dependencies[name] = sorted({active.get(key, key) for key in original} | set(active.values()))
            needed.update(dependencies[name])
        locations = {key: native.location(key) for key in sorted(needed)}
        selected = {}
        for name in locations.values():
            if name not in records:
                raise ValueError("Missing implementation record: " + name)
            offset, size = records[name]
            selected[name] = dict(offset=offset, size=size)
        # Keep shared contract bytes separate from the code accounting.
        # An absent symbol means unknown, an empty list is a known leaf.
        edges = {name: list(contracts[name]) for name in variants if name in contracts}
        shared = {}
        for name in sorted({key for row in edges.values() for key in row}):
            if name not in records:
                raise ValueError("Missing shared contract record: " + name)
            offset, size = records[name]
            shared[name] = dict(offset=offset, size=size)
        result = dict(units=locations, records=selected, imports=dependencies, unindexed=unindexed,
                      contract_imports=edges, contract_records=shared)
        if catalog is not None:
            from ._entry_catalog import entry_name

            locations, blocks = {}, {}
            for name in variants:
                member, start, length = catalog.location(entry_name(name))
                record = catalog.records[member]
                if record not in records:
                    raise ValueError("Missing entry record: " + record)
                offset, size = records[record]
                blocks[record] = dict(offset=offset, size=size)
                locations[name] = dict(member=member, record=record, offset=start, size=length)
            result.update(entry_locations=locations, entry_records=blocks)
        return result

    def trace(self, definition, target, *, owner=None, symbol=None):
        """Trace entry choices without importing Host modules or preparing code."""
        from ._package import _entry_contract

        target = "x64" if target == "cpu" else target
        if target not in self.document["targets"]:
            raise ValueError("Unavailable library target")
        variants = self.implementations(definition, owner=owner, symbol=symbol)
        selection = self.section("selection")
        bindings = {key: row for symbol in variants for key, row in self._bindings.get(symbol, {}).items()}
        entries = self._entries(variants)
        base = dict(self.section("context"), entries=entries, entry_bindings=bindings, files={},
                    **self.section("rules"))
        if owner is not None:
            base.update(self.section("resources"))
        projected = self._select(base, target)
        contracts = {key: _entry_contract(projected, key) for key in (*entries, *bindings)}
        families = {}
        symbols = set(contracts)
        pending = dict(selection.get("entry_families", {}))
        while pending:
            linked = {key for key, family in pending.items()
                      if any(row["symbol"] in symbols for row in family.get("variants", ()))
                      or not symbols.isdisjoint(family.get("owner_inputs", {}).values())}
            if not linked:
                break
            for key in linked:
                families[key] = pending.pop(key)
            symbols.update(linked)
        result = dict(implementations=variants, contracts=contracts, families=families,
                      capabilities=projected["target_capabilities"])
        if owner is not None:
            result["layouts"], result["field_groups"] = _layouts(projected, owner, contracts)
        return deepcopy(result)

    @cached_property
    def _native(self):
        path = (self.directory / "code.tcm").resolve(strict=True)
        if self.directory not in path.parents:
            raise ValueError("Code archive escapes package")
        check = hashlib.sha256()
        if path.stat().st_size > MAX_INPUT:
            raise ValueError("Numerical archive too large")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                check.update(block)
            if check.hexdigest() != self.document["tcm_sha256"]:
                raise ValueError("Package payload changed: code.tcm")
            with Archive(stream, budget=self._budget) as archive:
                def read(name):
                    return _object(archive.read(name)) if name in archive.NameToInfo else {}
                from ._native_records import DeviceIndex, NativeIndex

                if self.device:
                    return DeviceIndex(archive, read, lambda: self._symbols)
                return NativeIndex(archive, read)

    @cached_property
    def _implementation_catalog(self):
        catalog = self._native.catalog
        if catalog is None:
            return None
        # Numerical lookup uses the TCM's source directory. Check the external
        # object digest and namespace coverage without expanding every binding.
        self._read("definitions")
        if self.document["version"] >= 4:
            from ._library_catalog import check_coverage

            check_coverage(self._catalog, catalog.names, lambda: self.section("selection"))
        if "_symbols" in vars(self):
            catalog.check_definitions(self._symbols)
        return catalog

    def input_bindings(self, owner):
        """Retrieve the concrete input choices recorded for a source owner."""
        return deepcopy(self.section("selection").get("input_families", {}).get(owner, []))

    def implementations(self, definition, *, owner=None, symbol=None):
        """Resolve concrete symbols, including input-bound source methods."""
        catalog = self._implementation_catalog
        names = catalog.names if catalog is not None else self._names
        symbols = names.get(definition)
        if symbols is None:
            parent, _, leaf = definition.rpartition(".")
            families = self.section("selection").get("input_families", {})
            while parent and parent not in families:
                parent, _, tail = parent.rpartition(".")
                leaf = tail + "." + leaf
            symbols = set()
            for binding in families.get(parent, ()):
                concrete = binding["owner"]
                if owner is None or concrete == owner:
                    symbols.update(names.get(concrete + "." + leaf, ()))
            if not symbols:
                if parent in families and owner is not None:
                    raise ValueError(f"Select a concrete owner for {definition} from input_bindings({parent!r})")
                raise KeyError(definition)
        if symbol is not None:
            if symbol not in symbols:
                raise KeyError((definition, symbol))
            symbols = {symbol}
        return {symbol: self._native.implementation(symbol) for symbol in sorted(symbols)}

    @cached_property
    def _dependencies(self):
        # Source observations include inlined methods without a standalone
        # native route. Resolve each recipe once, without opening admission.
        from ._package_manifest import decode_manifest

        rows = {symbol: row for symbol, (_, _, row) in self._symbols.items()}
        entries = decode_manifest(dict(version=self.section("context")["version"], entries=rows,
                                       **self.section("rules")))["entries"]
        grouped, result = {}, {}

        def record(symbols, dependencies):
            for refs in dependencies.values():
                for _, ref in refs:
                    result.setdefault(".".join(ref[:2]), {}).setdefault(ref[2], set()).update(symbols)

        for symbol, row in rows.items():
            value = row.get("dependencies")
            if type(value) is int and isinstance(entries, _EntryRecords):
                grouped.setdefault(value, set()).add(symbol)
            elif value:
                record((symbol,), value)
        for index, symbols in grouped.items():
            record(symbols, entries.section(index))
        return result

    def source_consumers(self, helper):
        """Group observed source users by revision, including inlined calls."""
        return {key: self._users(symbols) for key, symbols in self._dependencies.get(helper, {}).items()}

    def consumers(self, helper):
        """Reverse lookup for the typed routes present in this archive."""
        return self._users(self._native.callers.get(helper, ()), native=True)

    def _users(self, symbols, *, native=False):
        # Walk the selected callers, not the entire forward directory per revision.
        catalog = self._implementation_catalog if native else None
        rows = self._symbols if catalog is None else None
        users = {}
        for symbol in sorted(symbols):
            if catalog is not None:
                if symbol not in catalog.primary:  # Native-only accessor
                    continue
                names = (catalog.primary[symbol], *catalog.aliases.get(symbol, ()))
            else:
                if symbol not in rows:
                    continue
                name, _, row = rows[symbol]
                names = {name, *row.get("definitions", ())}
            for name in names:
                users.setdefault(name, []).append(symbol)
        return {name: users[name] for name in sorted(users)}
