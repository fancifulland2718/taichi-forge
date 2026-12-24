"""Source ownership and local contract ranges in code.tcm.

A root ordinal refers to the sorted native symbol table. Each primary row is
[root, block, offset, length]. Other definition names point to the same root,
never to another copy of its contract. Native-only accessors have no row.
"""
from collections import defaultdict
from hashlib import sha256
import json
from urllib.parse import quote

from ._component_storage import _unique_record_fields
from ._entry_blocks import BLOCK_LIMIT, BLOCK_PREFIX, ENTRY_PREFIX, _block_payload, _groups

CATALOG = "entry_catalog.json"
PREFIX = "component_entry_blocks/v2/"
REQUIREMENT = "source_entry_catalog_v1"


def entry_name(symbol):
    return ENTRY_PREFIX + quote(symbol, safe="-_.") + ".json"


def _block(scope, number):
    return PREFIX + quote(scope, safe="-_.") + "/" + str(number) + ".bin"


def _bytes(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def pack_entries(headers, roots, read, *, retained=None):
    """Keep block boundaries local to a module or receiver, even after insertion."""
    symbols = sorted(roots)
    slots = {symbol: i for i, symbol in enumerate(symbols)}
    scopes = defaultdict(dict)
    aliases = defaultdict(list)
    for symbol in sorted(headers, key=lambda s: (headers[s]["definition"], s)):
        row = headers[symbol]
        definition = row["definition"]
        scope, _, leaf = definition.rpartition(".")
        scopes[scope][entry_name(symbol)] = leaf, slots[symbol]
        for name in sorted(set(row.get("definitions", ())) - {definition}):
            aliases[name].append(slots[symbol])

    retained = retained or {}
    directory = {}
    for scope, entries in sorted(scopes.items()):
        definitions = directory[scope] = {}
        # Reading a definition can also require a shared row dictionary.
        # Leave room for it by targeting smaller blocks. A single record
        # still follows the archive's existing standalone size rule.
        for number, group in enumerate(_groups(entries, read, retained, target=BLOCK_LIMIT // 2)):
            direct = group[0][2] > BLOCK_LIMIT
            yield group[0][0] if direct else _block(scope, number), _block_payload(group, retained, read)
            offset = 0
            for name, _, size in group:
                leaf, slot = entries[name]
                definitions.setdefault(leaf, []).append([slot, None if direct else number, offset, size])
                offset += size
    if directory:
        yield CATALOG, _bytes(dict(version=1, symbols=sha256(_bytes(symbols)).hexdigest(),
                                   scopes=directory, aliases=dict(sorted(aliases.items()))))


class EntryCatalog:
    """Bind the source directory to this archive once. Entry payloads stay lazy."""

    def __init__(self, raw, index):
        if sha256(raw).hexdigest() != index["entry_catalog_sha256"]:
            raise ValueError("Changed unified entry catalog")
        doc = json.loads(raw, object_pairs_hook=_unique_record_fields)
        symbols = sorted(index["entries"])
        members = index["members"]
        if (not isinstance(doc, dict) or set(doc) != {"version", "symbols", "scopes", "aliases"}
                or type(doc["version"]) is not int or doc["version"] != 1
                or doc["symbols"] != sha256(_bytes(symbols)).hexdigest()
                or not isinstance(doc["scopes"], dict) or not isinstance(doc["aliases"], dict)):
            raise ValueError("Invalid unified entry catalog")
        self.locations = {}
        self.primary = {}
        self.aliases = {}
        self.records = {}
        self.names = {}
        self.sizes = {}
        primary = set()
        for scope, definitions in doc["scopes"].items():
            if not isinstance(definitions, dict) or not definitions:
                raise ValueError("Invalid entry scope")
            for leaf, variants in definitions.items():
                if not leaf or "." in leaf or not isinstance(variants, list) or not variants:
                    raise ValueError("Invalid entry definition")
                name = scope + "." + leaf if scope else leaf
                for row in variants:
                    if not isinstance(row, list) or len(row) != 4:
                        raise ValueError("Invalid entry location")
                    slot, number, start, size = row
                    if (type(slot) is not int or not 0 <= slot < len(symbols) or slot in primary
                            or type(start) is not int or type(size) is not int or size <= 0):
                        raise ValueError("Invalid entry slot or range")
                    primary.add(slot)
                    symbol = symbols[slot]
                    key = entry_name(symbol)
                    self.primary[symbol] = name
                    self.names.setdefault(name, set()).add(symbol)
                    if number is None:
                        if start or size <= BLOCK_LIMIT or key not in members:
                            raise ValueError("Invalid standalone entry")
                        block = key
                    else:
                        if type(number) is not int or number < 0 or key in members:
                            raise ValueError("Invalid entry block")
                        block = _block(scope, number)
                        if block not in members or start != self.sizes.get(block, 0) or start + size > BLOCK_LIMIT:
                            raise ValueError("Invalid entry block range")
                    self.locations[key] = block, start, size
                    self.sizes[block] = start + size
                    self.records[block] = members[block]
        for name, slots in doc["aliases"].items():
            if not name or not isinstance(slots, list) or not slots:
                raise ValueError("Invalid entry aliases")
            users = self.names.setdefault(name, set())
            for slot in slots:
                if type(slot) is not int or slot not in primary or symbols[slot] in users:
                    raise ValueError("Invalid entry alias")
                users.add(symbols[slot])
                self.aliases.setdefault(symbols[slot], []).append(name)
        if {k for k in members if k.startswith((BLOCK_PREFIX, PREFIX, ENTRY_PREFIX))} != self.sizes.keys():
            raise ValueError("Incomplete entry block directory")

    def check_definitions(self, rows):
        """Compare concrete owners and aliases once both views are open."""
        if self.primary.keys() != rows.keys():
            raise ValueError("Entry catalog and definitions cover different symbols")
        for symbol, (name, _, row) in rows.items():
            if name != self.primary[symbol]:
                raise ValueError("Entry catalog has a different primary definition")
            aliases = set(row.get("definitions", ()))
            aliases.discard(name)
            if aliases != set(self.aliases.get(symbol, ())):
                raise ValueError("Entry catalog has different aliases")

    def location(self, name):
        if name not in self.locations:
            raise ValueError(f"Missing catalog entry: {name!r}")
        return self.locations[name]

    def read(self, name, read):
        block, start, size = self.location(name)
        data = read(block)
        if len(data) != self.sizes[block]:
            raise ValueError("Invalid entry block size")
        return data[start:start + size]


def device_catalog(members, read):
    """Use the device module's own symbol inventory for ordinal resolution."""
    lines = read("__content__").decode().splitlines()
    symbols = [line.split(":", 1)[1] for line in lines if line.startswith("component_entry:")]
    checks = [line.split(":", 1)[1] for line in lines if line.startswith("entry_catalog_sha256:")]
    if len(symbols) != len(set(symbols)) or len(checks) != 1:
        raise ValueError("Invalid device entry inventory")
    return load_catalog(dict(entries=symbols, members={name: name for name in members},
                             entry_catalog_sha256=checks[0]), read)


def load_catalog(index, read):
    if "entry_catalog_sha256" in index:
        try:
            raw = read(CATALOG)
        except KeyError as error:
            raise ValueError("Missing unified entry catalog") from error
        return EntryCatalog(raw, index)
    if any(key.startswith(PREFIX) for key in index.get("members", {})):
        raise ValueError("Missing unified entry catalog")
    return None
