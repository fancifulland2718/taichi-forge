"""Public Host names of a unified application, independent of source discovery."""
from hashlib import sha256
import json
import keyword


def _qualified(name):
    return isinstance(name, str) and all(part.isidentifier() and not keyword.iskeyword(part)
                                         for part in name.split("."))


def public_contract(value):
    if not isinstance(value, dict) or value.keys() != {"name", "default", "exports"}:
        raise ValueError("A distribution needs name, default and exports")
    name, default, routes = value["name"], value["default"], value["exports"]
    if not _qualified(name) or not _qualified(default):
        raise ValueError("Invalid distribution name or default")
    if (not isinstance(routes, dict) or default not in routes
            or not all(_qualified(key) and _qualified(module) for key, module in routes.items())):
        raise ValueError("Expected public module names mapped to Host modules, including the default")
    return dict(name=name, default=default, exports=dict(sorted(routes.items())))


def publication(base, contract):
    if contract is None:
        # Existing positional calls publish the application closure and
        # promise that the first source module is the default Host.
        roots = base["module_roots"]
        contract = dict(name=base["entry_module"], default=base["entry_module"],
                        exports={name: name for name in roots}, visibility="application")
    return validate(contract, base)


def validate(contract, base=None):
    if not isinstance(contract, dict):
        raise ValueError("Missing unified distribution")
    value = dict(contract)
    visibility = value.pop("visibility", None)
    checked = public_contract(value)
    if visibility == "application":
        if any(k != v for k, v in value["exports"].items()):
            raise ValueError("Implicit application exports must use their source names")
        checked["exports"] = dict(value["exports"])
    elif visibility != "explicit":
        raise ValueError("Invalid distribution visibility")
    checked["visibility"] = visibility
    if base is not None:
        modules = set(base["application_modules"])
        files = base["files"]
        for public, source in checked["exports"].items():
            prefix = "host/" + source.replace(".", "/")
            if (source not in modules or source not in base.get("sources", modules)
                    or (prefix + ".py" in files) == (prefix + "/__init__.py" in files)):
                raise ValueError(f"Unresolved public Host module {public!r} -> {source!r}")
    return checked


def fingerprint(contract):
    return sha256(json.dumps(contract, separators=(",", ":")).encode()).hexdigest()
