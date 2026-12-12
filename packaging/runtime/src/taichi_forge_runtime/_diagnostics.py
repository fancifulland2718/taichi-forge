"""Cold, JSON-safe diagnostics shared by the runtime and the JIT package."""

from dataclasses import asdict
import hashlib
import platform

from . import _native
from ._contracts import runtime_contract_manifest


def file_facts(path):
    """Identify the file currently on disk without sharing its location."""
    digest = hashlib.sha256()
    size = 0
    try:
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                size += len(block)
                digest.update(block)
    except OSError:
        return None
    return {"sha256": digest.hexdigest(), "bytes": size}


def fault_facts(fault, include_sensitive):
    snapshot = asdict(fault)
    first = snapshot["first_fault"]
    if first:
        first["origin_confirmed"] = False
        first["sequence_role"] = "observation" if first["sequence"] else "unknown"
        if not include_sensitive:
            first.pop("message")
            first.pop("operation")
    return snapshot


def runtime_report(backend, fault, *, include_sensitive, error):
    result = {
        "schema_version": 1,
        "backend": backend,
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "fault": fault_facts(fault, include_sensitive),
        "sensitive_details": include_sensitive,
        "unavailable": [],
        "unavailable_reasons": {},
    }
    if error is not None:
        result["exception"] = {"type": type(error).__name__}
        if include_sensitive:
            result["exception"]["message"] = str(error)
    # A monolithic JIT build need not have a separate C runtime. Never
    # select a second library to fill out the report.
    path = _native.loaded_path()
    if path:
        result["runtime_file"] = file_facts(path)
        try:
            contract = dict(runtime_contract_manifest())
            contract["features"] = dict(contract["features"])
            result["build"] = contract
        except (AttributeError, RuntimeError, OSError):
            result["unavailable"].append("build")
            result["unavailable_reasons"]["build"] = "contract_unavailable"
    return result
