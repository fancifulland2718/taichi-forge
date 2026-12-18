"""Optional live progress for the package producer and its build workers."""

import os
import sys
import time


def build_environment():
    # Scratch locations and stream encoding affect the launcher, not the
    # numerical request. Keep compiler options and application variables.
    environment = dict(os.environ)
    for name in ("TEMP", "TMP", "TMPDIR", "PYTHONIOENCODING", "TI_AOT_BUILD_LOG", "CODEX_TOOL_CALL_ID"):
        environment.pop(name, None)
    return environment


def build_log(label):
    if os.environ.get("TI_AOT_BUILD_LOG") == "1":
        return _BuildLog(label)
    return None


class _BuildLog:
    def __init__(self, label):
        self.label = label
        self.start = time.perf_counter()
        self.current = None
        self.entry_seconds = {}

    def write(self, message):
        print(f"[AOT {self.label}] {message}", file=sys.stderr, flush=True)

    def stage(self, name):
        now = time.perf_counter()
        if self.current is not None:
            self.write(f"finished {self.current} ({now - self.since:.3f}s)")
        self.current = name
        self.since = now
        if name is not None:
            self.write(name)

    def finish(self):
        self.stage(None)
        if self.entry_seconds:
            self.write("slowest definitions (included in numerical build time):")
            for name, elapsed in sorted(self.entry_seconds.items(), key=lambda item: -item[1])[:5]:
                self.write(f"  {elapsed:.3f}s  {name}")
        self.write(f"complete ({time.perf_counter() - self.start:.3f}s)")

    def definitions(self, definitions, module, source_number, source_count, statistics):
        entries = list(definitions)
        for i, entry in enumerate(entries, 1):
            name = entry.get("function_identity") or f"{module}.{entry['name']}"
            action = f"[source {source_number}/{source_count}, entry {i}/{len(entries)}] {name}"
            self.write(action)
            before = statistics() if statistics else None
            start = time.perf_counter()
            yield entry
            elapsed = time.perf_counter() - start
            self.entry_seconds[name] = self.entry_seconds.get(name, 0.0) + elapsed
            detail = ""
            if before is not None:
                after = statistics()
                detail = ", ".join(
                    f"{label}={after[key] - before[key]}"
                    for label, key in (("restored", "unified_capture_restores"),
                                       ("native-reused", "unified_root_reuses"),
                                       ("emitted", "unified_root_emissions"))
                )
                detail = " " + detail
            self.write(f"finished {action} ({elapsed:.3f}s){detail}")
