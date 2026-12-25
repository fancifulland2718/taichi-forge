"""Build-owned definitions, streamed into the existing AOT Module builder."""

import copy
import gc
import hashlib
import json
from collections import deque
from types import SimpleNamespace

from taichi_forge.lang._function_library import FunctionLibrary


def definition_symbol(code):
    options = {"opt_level": code.kernel.opt_level}
    identity = json.dumps([code.semantic_key, options], sort_keys=True).encode("utf8")
    return "definition_" + hashlib.sha256(identity).hexdigest()


class PackageCompilation(FunctionLibrary):
    """Keep compiled artifacts and contracts, not every producer frontend AST.

    Ordinary Kernel/Component caches belong to callers. Only private copies
    participate in this transaction; metadata-only candidates can still prove
    sharing while walking further owner/layout choices. Native builders own
    their exported payload independently of the source-definition lease.
    """

    # Bound both lookup work for a typed call and extra native definitions
    # across the whole build, counting shared descendants only once.
    # Keep enough choices for a second traversal of a small product of
    # static flags without letting one identity consume the whole budget.
    _prior_choice_limit = 16
    _prior_definition_limit = 64

    def __init__(self, *, portable=False):
        super().__init__()
        self.portable = portable
        self.infer_value_returns = portable
        self.module = None
        self.kernels = {}
        self.candidate_indices = {}
        self.dense_projections = {}
        self.dense_placements = {}
        self.dense_member_access = {} if portable else None
        self.dense_recipe_versions = {}
        self.exported = {}
        self.resource_effects = {}
        self.retired_function_definitions = 0
        self.schedule_guard = None
        self.static_preparation = None
        self.static_policies = {}
        self.spirv_dependencies = None
        self.field_trees = []
        self._automatic_gc = None
        self._retained_functions = {}
        self._prior_functions = {}
        self._live_definition_count = 0
        self._released = False
        self.object_kernel = None
        self.capture_cache = None
        self.capture_scope = None
        self.entry_scopes = {}
        self._input_paths = {}
        self._contract_rows = {}

    def __enter__(self):
        from taichi_forge.aot._component import _definition_digests

        self._digest_token = _definition_digests.set({})
        return self

    def attach(self, module, *, function_library=False):
        from taichi_forge._lib import core

        module._aot_builder._enable_streaming_exports()
        self.module = module
        self.function_library = function_library

        if function_library and module._arch == core.vulkan:
            from taichi_forge.lang import impl
            from taichi_forge.lang._jit_function_library import FunctionDependencyAnalysis

            def declared_static(owner, path):
                capture = getattr(impl.get_runtime().current_kernel, "_deployment_context", None)
                return capture is not None and capture.producer_static_member(owner, path)

            self.allow_spirv = True
            self.array_descriptor_arguments = True
            self.spirv_dependencies = FunctionDependencyAnalysis(
                allow_fields=False, package_fields=True, declared_static=declared_static, bodies=self._bodies)
        # Discovery has finished. Keep short-lived lowering cycles in the young
        # generations until each private definition is sealed. Otherwise the
        # automatic collector can promote them, requiring a scan of the entire
        # live engine declaration graph for every exported binding.
        self._automatic_gc = gc.isenabled()
        gc.disable()

    def streaming_export_statistics(self):
        # A progress callback can outlive the build in an exception traceback.
        # Resolve the builder here so _release() can close its export streams.
        return self.module._aot_builder._streaming_export_statistics()

    def entry(self, entry):
        from taichi_forge.lang.kernel_impl import Kernel, TaichiCallableTemplateMapper
        from .entry_topology import PackageCandidates

        source = entry._primal
        if source not in self.kernels:
            # Preserve typed free/closure entry signatures and decorator policy,
            # which may be richer than re-reading func.__annotations__.
            kernel = copy.copy(source)
            kernel.kernel_counter = Kernel.counter
            Kernel.counter += 1
            kernel.reset()
            kernel.kernel_cpp = None
            kernel.mapper = TaichiCallableTemplateMapper(kernel.arguments, kernel.template_slot_locations)
            kernel._package_compilation = self
            kernel.runtime.kernels.add(kernel)
            self.kernels[source] = kernel
            self.candidate_indices[kernel] = PackageCandidates()
        return SimpleNamespace(_primal=self.kernels[source], _kernel_owner=getattr(entry, "_kernel_owner", None))

    def library_function(self, source, args, *, dependencies=None):
        if not self.function_library or not self.thread_local_call and not (
                self.portable and self._function_template(source)[3]):
            return None
        if self.spirv_dependencies is not None:
            # The component records resource captures just as it does on LLVM.
            # SPIR-V binds those descriptor slots within each task.
            if source.is_real_function or source.pyfunc:
                return None
        if (self.static_preparation is not None
                and self.static_preparation.requires_task_context(source, args)):
            # Direct syntax checks miss SIMT operations in inline callees.
            # Keep the existing task boundary instead of extracting a wrapper
            # whose transitive body requires that task's execution context.
            return None
        function = super().library_function(source, args, dependencies=dependencies, analysis=self.spirv_dependencies)
        if function is not None:
            # Retain the source ti.func's backend policy, just as JIT does.
            # Archive a callable body. Materialization applies the hint after
            # any binding-specific constants have been supplied.
            function._backend_inline_function = True
            function._array_descriptor_arguments = self.array_descriptor_arguments
        return function

    def reuse_function(self, identity, context):
        state = self._retained_functions.get(identity)
        if state is not None and state["dependencies"].matches(context):
            return state
        for prior in self._prior_functions.get(identity, ()):
            if prior["dependencies"].matches(context):
                return prior
        return None

    def _remember_choices(self, previous, keep):
        # Portable discovery can alternate static choices across adjacent
        # entries. Keep only displaced, already validated implementations.
        # A parent needs every callee it references, even if another entry
        # has replaced that callee in the current working set.
        recent = {}
        for identity, state in previous.items():
            if state is not self._retained_functions.get(identity) and state["dependencies"].static:
                recent[identity] = [state]
        for identity, states in self._prior_functions.items():
            recent.setdefault(identity, []).extend(states)

        prior = {}
        # Charge only definitions that would otherwise be retired. Recompute
        # each time so a shared child starts costing a slot as soon as the
        # current working set drops it.
        # A narrow entry can displace a wide family just before its next
        # variant. Borrow vacated slots without raising the previous live
        # count, capped at one extra history window even after a huge entry.
        limit = self._prior_definition_limit
        remaining = min(2 * limit, max(limit, self._live_definition_count - len(keep)))
        for identity, states in recent.items():
            active = self._retained_functions.get(identity)
            kept = []
            for state in states:
                if state is active or any(s is state for s in kept):
                    continue
                needed = state["definitions"] - keep
                if len(needed) <= remaining:
                    kept.append(state)
                    keep.update(needed)
                    remaining -= len(needed)
                    if len(kept) == self._prior_choice_limit:
                        break
            if kept:
                prior[identity] = kept
        self._prior_functions = prior

    def _retain_functions(self, code):
        # Each typed function family owns the variants needed by its latest
        # successful entry. Unrelated entries do not evict that working set.
        # Portable builds separately bound the additional history below.
        # A single entry may legitimately need several variants of one family.
        states, code._function_states = code._function_states, {}
        owned = {function for function in self.functions.values() if function is not None}
        available = {**self._retained_functions, **states}
        current = {definition for state in states.values() for definition in state["definitions"]}
        touched = {function for function, _ in current}
        eligible = {
            (identity[0], state["key"].instance_id)
            for identity, state in available.items()
            if identity[0] in owned and not state["recursive"] and state["local_index"] is None
            # Shared allocation IDs belong to one entry's capture.
            and not state.get("model_shared")
            and "dependencies" in state and state["dependencies"].reusable()
            and (identity[0] not in touched or (identity[0], state["key"].instance_id) in current)
        }
        # Definitions are transitive. Replacing a leaf also removes every old
        # parent that still calls it, including parents absent from this entry.
        # Reused parents carry their descendants even when those callees were
        # not visited separately by this capture.
        previous = self._retained_functions
        self._retained_functions = {
            identity: state for identity, state in available.items()
            if (identity[0], state["key"].instance_id) in eligible and state["definitions"] <= eligible
        }
        keep = self._current_definitions()
        if self.portable:
            self._remember_choices(previous, keep)
            self._live_definition_count = len(keep)
        return keep

    def _current_definitions(self):
        return {
            definition for state in self._retained_functions.values() for definition in state["definitions"]
        }

    def _retained_definitions(self):
        keep = self._current_definitions()
        for states in self._prior_functions.values():
            for state in states:
                keep.update(state["definitions"])
        return keep

    def _release_functions(self, keep=()):
        for function in self.functions.values():
            if function is not None:
                # These are build-owned copies, never the ordinary JIT Func's
                # definitions. Program retains native shells; dropping Python
                # handles alone would keep every callee's frontend IR alive.
                for key, definition in list(function.taichi_functions.items()):
                    if (function, key) in keep:
                        continue
                    definition._retire_definition()
                    self.retired_function_definitions += 1
                    del function.taichi_functions[key]
                # Callbacks own Python AST/Expr cycles. The retained native
                # Function already owns its body and needs no callback lease.
                function.compiled = {}

    def _frozen_row(self, row):
        """Intern only plain immutable JSON arrays after sealing a contract."""
        if not isinstance(row, list):
            return row
        from .capture_cache import _tuples

        key = json.dumps(row, separators=(",", ":")).encode("ascii")
        stored = self._contract_rows.get(key)
        if stored is None:
            stored = _tuples(row)
            try:
                hash(stored)
            except TypeError:
                return row  # A nested mapping still needs private ownership.
            self._contract_rows[key] = stored
        return stored

    def retain_contract(self, contract):
        if not self.portable:
            return
        # Individual array rows are read-only on the sealed side. Keep each
        # entry's mutable maps and ordered columns. Rebinding and public
        # inspection go through code.contract and get fresh JSON values.
        for column in ("captures", "methods", "functions", "dense_access", "resource_conditions"):
            rows = contract.get(column)
            if rows:
                contract[column] = [self._frozen_row(row) for row in rows]
        for column in ("access_paths", "members", "dimensions"):
            items = contract.get(column)
            if items:
                contract[column] = {key: self._frozen_row(row) for key, row in items.items()}
        self.retain_input_paths(contract)

    def retain_input_paths(self, contract):
        reads = contract.get("input_requirements")
        if not reads or not self.portable:
            return
        for name, paths in reads.items():
            # Match complete alternatives first. Different alternatives can
            # still reuse their long ordered branches across render variants.
            key = json.dumps(paths, separators=(",", ":")).encode("ascii")
            stored = self._input_paths.get(key)
            if stored is None:
                stored = tuple(self._frozen_row(path) for path in paths)
                if any(not isinstance(path, tuple) for path in stored):
                    continue
                self._input_paths[key] = stored
            reads[name] = stored

    def compile(self, code):
        """Export each discovered implementation before exploring its neighbors."""
        identity = code.kernel, code.key
        if identity in self.exported:
            return
        if code.kernel not in self.kernels.values():
            raise RuntimeError("Package compilation cannot retire a caller-owned kernel")
        symbol = definition_symbol(code)
        code.export(self.module, symbol)
        self.retain_contract(self.module._component_entries[symbol]["contract"])
        if self.capture_scope is not None:
            self.capture_cache.remember_capture(self.capture_scope, code, self.module, symbol)
        if self.object_kernel is code.kernel:
            code._build_object_key = self.module._aot_builder._build_object_key(
                symbol, code.kernel.compiled_kernels[code.key])
        self.resource_effects[identity] = self.module._aot_builder._kernel_resource_effects(symbol)
        self.module._aot_builder._seal_kernel_export(symbol)
        self.exported[identity] = symbol
        # Definition packages finish with archive(), not an execution-plan
        # builder. Retain the reserved name (and fail-closed collision check),
        # while releasing the Module's Python source handle. Public Module and
        # Component export keep their ordinary reusable source ownership.
        self.module._exported_kernels[symbol] = identity
        code.kernel.compiled_kernels.pop(code.key)
        code.kernel.kernel_cpp = None
        self._release_functions(self._retain_functions(code))
        # Automatic GC is paused, so the lowering cycles are still young.
        # On CPython 3.14 an incremental collection (1) can defer even those
        # cycles. Collect young objects explicitly before sweeping native IR.
        gc.collect(0)
        code.runtime.collect_unused_kernel_definitions(force=True)

    def symbol(self, code):
        return self.exported[(code.kernel, code.key)]

    def effects(self, identity):
        # package_effects projects the full compiler metadata once per
        # physical entry. All bindings then use the manifest's access facts.
        if identity in self.resource_effects:
            return self.resource_effects.pop(identity)
        return self.module._aot_builder._kernel_resource_effects(self.exported[identity])

    def discard_capture(self, kernel):
        """Retire build-owned IR after an inadmissible resource selection.

        The explorer must first drop the exception/traceback and retain only
        its dependency facts. Failed captures never reach compile()'s normal
        retirement path, while automatic cyclic GC is disabled for the build.
        """
        if kernel not in self.kernels.values():
            raise RuntimeError("Package compilation cannot retire a caller-owned kernel")
        kernel.kernel_cpp = None
        # Failed captures never publish their states. Keep the last successful
        # closure intact, retiring only definitions created by the failed try.
        self._release_functions(self._retained_definitions())
        gc.collect(0)
        kernel.runtime.collect_unused_kernel_definitions(force=True)

    def __exit__(self, *exception):
        from taichi_forge.aot._component import _definition_digests

        try:
            self._release()
        finally:
            _definition_digests.reset(self._digest_token)
            if self._automatic_gc is not None:
                if self._automatic_gc:
                    gc.enable()
                else:
                    gc.disable()

    def release_candidates(self):
        """Finish exploration before allocating the archive and link tables."""
        for kernel in self.kernels.values():
            kernel._component_candidates.clear()
        self.candidate_indices.clear()
        self.entry_scopes.clear()
        self._contract_rows.clear()
        self.resource_effects.clear()
        self.static_preparation = None
        self._input_paths.clear()
        self.dense_projections.clear()
        self.dense_placements.clear()
        if self.dense_member_access is not None:
            self.dense_member_access.clear()
        self.dense_recipe_versions.clear()

    def _release(self):
        from taichi_forge.lang import impl

        if self._released:
            return
        self.release_candidates()
        # Also release incomplete definitions after a failed build. This never
        # clears user caches or touches submitted executable handles.
        for kernel in self.kernels.values():
            kernel.compiled_kernels.clear()
            kernel.kernel_cpp = None
        self.exported.clear()
        self._retained_functions.clear()
        self._prior_functions.clear()
        self._live_definition_count = 0
        self._release_functions()
        self.functions.clear()
        self._function_variants.clear()
        self._function_templates.clear()
        self._bodies.clear()
        self.kernels.clear()
        if self.module is not None:
            # Failed builds may have exported a native asset before its Python
            # contract validation failed. Drop the build-owned builder as well.
            self.module._aot_builder = None
            self.module._exported_kernels.clear()
            self.module._kernels.clear()
            self.module = None
        gc.collect()
        impl.get_runtime().collect_unused_kernel_definitions(force=True)
        # Only construct_fields registers these private layout witnesses.
        # Ordinary Module exports and caller-owned Fields retain their trees.
        # Retire after the builder and definition leases have been released.
        runtime = impl.get_runtime()
        retired_trees = False
        try:
            while self.field_trees:
                tree = self.field_trees[-1]
                if not tree.destroyed:
                    # All private code leases are gone. Each native retirement
                    # still validates/notifies its dependents; scan the shared
                    # Python kernel cache once after the owned batch, not once
                    # for every compile-only layout witness.
                    tree._destroy(clear_compiled_functions=False)
                    retired_trees = True
                self.field_trees.pop()
        finally:
            # A partial failure retains the remaining ownership for a retry.
            # Remove retired queued wrappers without materializing live trees.
            with runtime._kernel_compilation_lock:
                runtime._pending_aot_snode_trees = deque(
                    tree for tree in runtime._pending_aot_snode_trees if not tree.destroyed
                )
            if retired_trees:
                # Also release cache leases for the successful prefix if a
                # later tree failed. Remaining trees stay owned for retry.
                runtime.clear_compiled_functions()
        self._released = True
