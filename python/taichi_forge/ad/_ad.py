"""Taichi automatic differentiation module.

This module supplies two decorators for users to customize their
gradient computation task.
"""

import warnings
from math import prod

import numpy as np
import taichi_forge.types.primitive_types as types
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.lang.argpack import ArgPack, ArgPackType
from taichi_forge.lang.enums import AutodiffMode, SNodeGradType
from taichi_forge.lang.expr import Expr
from taichi_forge.lang.field import Field, ScalarField
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang.kernel_impl import Kernel, kernel
from taichi_forge.lang.matrix import MatrixType
from taichi_forge.lang.snode import SNode
from taichi_forge.lang.struct import Struct, StructType
from taichi_forge.lang.util import to_numpy_type
from taichi_forge.types import ndarray, template

from taichi_forge import _snode


class GradChecker:
    def __init__(self, loss, to_check):
        self.to_check = to_check
        self.loss = loss
        self.eps_range = 2.0 ** np.arange(-3, -30, -2).astype(np.float64)
        self.result = [None] * len(to_check)

    def capture(self):
        # Tape initializes its loss and materializes fields before this point.
        # Construction can precede entry and must not freeze stale inputs.
        self.all_fields = get_all_fields()
        self.backups = save_all_fields(self.all_fields)

    def add_calls(self, calls, call_kwargs=None):
        self.calls = calls
        self._call_kwargs = call_kwargs if call_kwargs is not None else [None] * len(calls)

    def _replay_calls(self):
        for (func, args), kwargs in zip(self.calls, self._call_kwargs):
            if kwargs:
                func(*args, **kwargs)
            else:
                func(*args)

    def check_grad(self):
        assert self.loss.dtype == types.f64, "Only f64 is supported when checking grad."
        final_state = save_all_fields(self.all_fields)
        try:
            self._check_grad()
        finally:
            # Numerical replays must not leave perturbed inputs or outputs,
            # including when a callback raises or the gradient comparison fails.
            restore_all_fields(self.all_fields, final_state)

    def _check_grad(self):
        @kernel
        def x_pos(x: template(), tangent_np: ndarray(), eps: types.f64):
            for I in impl.grouped(x):
                x[I] += eps * tangent_np[I]

        @kernel
        def x_neg(x: template(), tangent_np: ndarray(), eps: types.f64):
            for I in impl.grouped(x):
                x[I] -= eps * tangent_np[I]

        for i, x in enumerate(self.to_check):
            if x is self.loss:
                self.result[i] = True
                continue

            check_pass = False

            re_range = []
            for eps in self.eps_range:
                tangent_np = np.array(np.random.rand(*x.shape)).astype(np.float64)

                restore_all_fields(self.all_fields, self.backups)
                x_pos(x, tangent_np, eps)
                self._replay_calls()
                loss_pos = self.loss.to_numpy()

                restore_all_fields(self.all_fields, self.backups)
                x_neg(x, tangent_np, eps)
                self._replay_calls()
                loss_neg = self.loss.to_numpy()

                ip_numerical = (loss_pos - loss_neg) * 0.5 / eps
                x_grad_np = x.grad.to_numpy()
                extra_dim = x_grad_np.ndim - tangent_np.ndim
                if extra_dim == 1:
                    tangent_np = np.expand_dims(tangent_np, axis=-1)
                if extra_dim == 2:
                    tangent_np = np.expand_dims(tangent_np, axis=-1)

                ip_autodiff = np.sum(x_grad_np * tangent_np)
                err = abs(ip_autodiff - ip_numerical)
                if ip_numerical != 0:
                    re = err / abs(ip_autodiff)
                else:
                    re = err / (abs(ip_autodiff) + 1e-20)
                re_range.append(re)

                if err * 100 <= abs(ip_autodiff):
                    check_pass = True
                    break

            self.result[i] = check_pass

            if not check_pass:
                print(
                    "variable",
                    i,
                    "has relative error",
                    min(re_range),
                    ", expected relative error 0.01",
                )
            else:
                print("variable", i, "passes grad check")

        assert all(self.result), "Grad check failed: Not all variables pass grad check"


def get_all_fields():
    def visit(node, fields):
        for _i in range(node.ptr.get_num_ch()):
            ch = node.ptr.get_ch(_i)
            if not ch.is_place():
                visit(SNode(ch), fields)
            else:
                if not ch.is_primal():
                    continue
                fields.append(ScalarField(Expr(ch.get_expr())))

    fields = []
    for root_fb in _snode.FieldsBuilder._finalized_roots():
        visit(root_fb, fields)
    return fields


def save_all_fields(all_fields):
    return [x.to_numpy() for x in all_fields]


def restore_all_fields(all_fields, backups):
    assert len(all_fields) == len(backups)
    for f, x in zip(all_fields, backups):
        f.from_numpy(x)


def _pack_tree(root):
    yield root
    for child in root._members:
        if isinstance(child, ArgPack):
            yield from _pack_tree(child)


class Tape:
    def __init__(self, loss=None, clear_gradients=True, validation=False, grad_check=None):
        """A context manager for reverse mode autodiff :class:`~taichi_forge.ad.Tape`. The
        context manager would catching all of the callings of functions that
        decorated by :func:`~taichi_forge.lang.kernel_impl.kernel` or
        :func:`~taichi_forge.ad.grad_replaced` under `with` statement, and calculate
        all the partial gradients of a given loss variable by calling all of the
        gradient function of the callings caught in reverse order while `with`
        statement ended.

        Reverse replay uses the vector, matrix and struct values passed at
        each kernel call. Assigning a member of a recorded ArgPack preserves
        its previous values for replay. Arrays and other resources remain
        references, including those in nested packs.

        See also :func:`~taichi_forge.lang.kernel_impl.kernel` and
        :func:`~taichi_forge.ad.grad_replaced` for gradient functions.

        Args:
            loss(:class:`~taichi_forge.lang.expr.Expr`): The loss field, which shape should be ().
            clear_gradients(bool): For a Taichi loss, clear Field gradients at
                entry and the gradients of recorded Taichi ndarray arguments
                once before backward. False preserves cross-Tape accumulation.
                The loss gradient is always seeded with one.
            validation(Bool): In debug mode on backends with assertions, check
                for writes after reads of differentiable Fields and ndarrays.
                Array markers are separate from the gradients and shared by
                all validation launches in this Tape.
            grad_check(List[Field]): List of fields that need to check gradients.

        Example::

            >>> @ti.kernel
            >>> def sum(a: ti.float32):
            >>>     for I in ti.grouped(x):
            >>>         y[None] += x[I] ** a
            >>>
            >>> with ti.ad.Tape(loss = y):
            >>>     sum(2)
        """
        self.calls = []
        self._call_kwargs = []
        self.modes = []
        self.entered = False
        self.gradient_evaluated = False
        self.clear_gradients = clear_gradients
        self.validation = validation
        self.runtime = impl.get_runtime()
        if not self.runtime.prog.config().debug and self.validation:
            warnings.warn(
                "Debug mode is disabled, autodiff valid check will not work. Please specify `ti.init(debug=True)` to enable the check.",
                Warning,
            )
            self.validation = False
        elif self.validation and not _ti_core.is_extension_supported(
            self.runtime.prog.config().arch, _ti_core.Extension.assertion
        ):
            warnings.warn(
                f"Tape validation requires device assertions, unavailable on {self.runtime.prog.config().arch}. "
                "Gradients will run without access checks.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.validation = False
        self._array_markers = {} if self.validation else None
        self._pack_uses = {}
        self.eval_on_exit = loss is not None
        self.loss = loss
        self.grad_checker = None
        if grad_check:
            assert isinstance(grad_check, list), "grad_check should be a list of fields that need to check gradients."
            self.grad_checker = GradChecker(loss, grad_check)

    def __enter__(self):
        if self.entered:
            raise TaichiRuntimeError("A ti.ad.Tape() instance can be entered only once.")
        submission_state = self.runtime._active_graph_submissions
        if submission_state > 0:
            raise TaichiRuntimeError(
                "Cannot enter ti.ad.Tape() while another Python thread has an "
                "active Graph.run() host submission. Wait for that submission "
                "to return before starting automatic differentiation."
            )
        if (
            submission_state < 0
            or self.runtime.target_tape is not None
            or self.runtime.fwd_mode_manager is not None
        ):
            raise TaichiRuntimeError(
                "Cannot enter ti.ad.Tape() while another automatic AD context "
                "is active or being initialized. Runtime AD state is global."
            )
        self.runtime._active_graph_submissions = -1
        try:
            return self._enter_impl()
        finally:
            self.runtime._active_graph_submissions = 0

    def _enter_impl(self):
        self.entered = True

        if isinstance(self.loss, Field):
            impl.get_runtime().materialize()
            if len(self.loss.shape) != 0:
                raise RuntimeError("The loss of `Tape` must be a 0-D field, i.e. scalar")
            if not self.loss.snode.ptr.has_adjoint():
                raise RuntimeError(
                    "Gradients of loss are not allocated, please use ti.field(..., needs_grad=True)"
                    " for all fields that are required by autodiff."
                )
        elif isinstance(self.loss, Ndarray):
            if self.loss._get_nelement() != 1:
                raise RuntimeError("The loss of `Tape` must be an ndarray with only one element")
            if self.loss.grad is None:
                raise RuntimeError(
                    "Gradients of loss are not allocated, please set needs_grad=True for all ndarrays that are required by autodiff."
                )

        if isinstance(self.loss, (Field, Ndarray)):
            # Closed-over Fields may contribute to either kind of loss.
            if self.clear_gradients:
                clear_all_gradients()
            if self.validation:
                clear_all_gradients(gradient_type=SNodeGradType.ADJOINT_CHECKBIT)
            self.loss.fill(0.0)
        else:
            import torch  # pylint: disable=C0415

            if self.loss.numel() != 1:
                raise RuntimeError("The loss of `Tape` must be a tensor only contains one element")
            if not self.loss.requires_grad:
                raise RuntimeError(
                    "Gradients of loss are not allocated, please set requires_grad=True for all tensors that are required by autodiff."
                )
            with torch.no_grad():
                self.loss.fill_(0.0)

        if self.grad_checker:
            self.grad_checker.capture()

        # Attach the context manager to runtime
        self.runtime.target_tape = self
        return self

    def __exit__(self, _type, value, tb):
        self.runtime.target_tape = None
        self._pack_uses.clear()
        # Restore primal modes before any custom adjoints or grad_check
        # replays. These calls are outside the validated recording window.
        # Repeated calls may have recorded an already-transformed mode.
        for calls, mode in zip(reversed(self.calls), reversed(self.modes)):
            if mode is not None:
                calls[0].autodiff_mode = mode
        try:
            # Do not launch adjoints after the context body failed.  Besides
            # masking the original exception, those kernels would consume a
            # potentially partial primal trace.
            if self.eval_on_exit and _type is None:
                self.grad()
        finally:
            if self._array_markers is not None:
                self._array_markers.clear()

    def _validation_markers(self, array, allocate):
        # Only the validation primal uses the adjoint slot for checkbits.
        # The reverse kernel always receives the user's original gradient.
        key = id(array)
        if key not in self._array_markers:
            self._array_markers[key] = allocate()
        return self._array_markers[key]

    def _before_argpack_write(self, pack):
        # An immutable pack can be passed thousands of times. Keep its
        # existing native storage until a write actually changes this version.
        for root, (annotation, calls) in self._pack_uses.pop(pack, {}).items():
            snapshot = annotation.cast(root)
            for args, index in calls:
                args[index] = snapshot
            for member in _pack_tree(root):
                self._pack_uses.get(member, {}).pop(root, None)

    def _kernel_args(self, func, args):
        # Bind by annotation: template owners and ndarray resources (including
        # NumPy buffers) keep their identity through reverse replay.
        saved = args
        for i, param in enumerate(func.arguments):
            annotation = param.annotation
            if not isinstance(annotation, (MatrixType, StructType, ArgPackType)):
                continue
            if saved is args:
                saved = list(args)
            value = args[i]
            if isinstance(annotation, MatrixType):
                saved[i] = annotation(value)
            elif isinstance(annotation, StructType) and isinstance(value, Struct):
                saved[i] = annotation.cast(value)
            elif isinstance(annotation, ArgPackType) and isinstance(value, ArgPack):
                # Watch nested writes too, without scanning unrelated roots.
                version = self._pack_uses.get(value, {}).get(value)
                if version is None:
                    version = (annotation, [])
                    for member in _pack_tree(value):
                        self._pack_uses.setdefault(member, {})[value] = version
                version[1].append((saved, i))
        return saved

    def insert(self, func, args, kwargs=None):
        # Kernels with mode `AutodiffMode.NONE` and `AutodiffMode.VALIDATION` are all forward kernels.
        # The difference is there are `assert` for global data access rule check in VALIDATION kernels.
        if func.autodiff_mode not in (
            AutodiffMode.NONE,
            AutodiffMode.VALIDATION,
        ):
            raise TaichiRuntimeError(
                "ti.ad.Tape() can record only primal kernels; higher-order "
                "automatic differentiation is not supported."
            )
        call_kwargs = dict(kwargs) if kwargs else None
        if isinstance(func, Kernel):
            args = self._kernel_args(func, args)
        self.modes.append(func.autodiff_mode)
        if self.validation:
            func.autodiff_mode = AutodiffMode.VALIDATION
        self.calls.append((func, args))
        self._call_kwargs.append(call_kwargs)

    def insert_native(self, record):
        self.modes.append(None)
        self.calls.append((record, ()))
        self._call_kwargs.append(None)

    def _discard_calls_since(self, start):
        while len(self.calls) > start:
            func, _ = self.calls.pop()
            mode = self.modes.pop()
            self._call_kwargs.pop()
            if mode is not None:
                func.autodiff_mode = mode

    @staticmethod
    def _clear_ndarray_arg(arg, seen, annotation=None):
        if isinstance(arg, Ndarray):
            if isinstance(annotation, ndarray) and annotation.needs_grad is False:
                return
            grad = arg.grad
            if grad is not None and id(grad) not in seen:
                seen.add(id(grad))
                grad.fill(0)
        elif isinstance(arg, ArgPack):
            for member, anno in zip(arg._members, arg._annotations):
                Tape._clear_ndarray_arg(member, seen, anno)
        elif isinstance(arg, (tuple, list, dict)):
            if id(arg) in seen:
                return
            seen.add(id(arg))
            for member in arg.values() if isinstance(arg, dict) else arg:
                Tape._clear_ndarray_arg(member, seen)

    def _clear_recorded_ndarray_gradients(self):
        # Run outside recording: a fill may itself launch a kernel. Ignore
        # unrelated live arrays and the loss adjoint overwritten by the seed.
        seen = {id(self.loss.grad)}
        for (func, args), kwargs, mode in zip(self.calls, self._call_kwargs, self.modes):
            if mode is None:  # NativePrimitiveADRecord binds its own operands.
                args, kwargs = func.args, func.kwargs
            elif isinstance(func, Kernel):
                for arg, param in zip(args, func.arguments):
                    if isinstance(arg, (Ndarray, ArgPack)):
                        self._clear_ndarray_arg(arg, seen, param.annotation)
                continue
            elif getattr(func, "_no_grad", False):
                continue
            for arg in args:
                self._clear_ndarray_arg(arg, seen)
            if kwargs:
                self._clear_ndarray_arg(kwargs, seen)

    def grad(self):
        assert self.entered, "Before evaluating gradients tape must be entered."
        assert not self.gradient_evaluated, "Gradients of grad can be evaluated only once."

        # Set grad for loss
        if isinstance(self.loss, (Field, Ndarray)):
            if self.clear_gradients:
                self._clear_recorded_ndarray_gradients()
            self.loss.grad.fill(1.0)
        else:
            import torch  # pylint: disable=C0415

            if self.loss.grad is None:
                self.loss.grad = torch.ones_like(self.loss)
            else:
                with torch.no_grad():
                    self.loss.grad.fill_(1.0)

        for (func, args), kwargs in zip(reversed(self.calls), reversed(self._call_kwargs)):
            # we need to check whether "func" has "grad" attribute
            # since we insert write_int and write_float kernels to self.calls
            # e.g. x[None] = 0.0, this func has no grad attribute
            if hasattr(func, "grad"):
                if kwargs:
                    func.grad(*args, **kwargs)
                else:
                    func.grad(*args)

        self.gradient_evaluated = True
        if self.grad_checker:
            self.grad_checker.add_calls(self.calls, self._call_kwargs)
            self.grad_checker.check_grad()


def clear_all_gradients(gradient_type=SNodeGradType.ADJOINT):
    """Sets the gradients of all fields to zero."""
    impl.get_runtime().materialize()

    from taichi_forge.lang.field import (  # pylint: disable=C0415
        _dense_host_copy_value_type,
        _dense_native_field_is_contiguous,
        _dense_native_method_descriptor,
        _dense_value_type_size,
    )
    from taichi_forge.lang.misc import vulkan  # pylint: disable=C0415

    arch = impl.current_cfg().arch
    vulkan_batch_method_name = "vulkan_zero_dense_fields" if arch == vulkan else None

    def try_dense_native_clear_field(field):
        try:
            return field._try_native_dense_fill(0)
        except RuntimeError:
            return False

    def try_dense_native_clear_expr(expr):
        return try_dense_native_clear_field(ScalarField(Expr(expr)))

    def dense_packed_clear_info(node):
        num_children = node.ptr.get_num_ch()
        if num_children <= 1:
            return None
        try:
            node_key = (int(node.ptr.get_snode_tree_id()), int(node.ptr.id))
        except (AttributeError, TypeError, ValueError):
            return None
        fields = []
        for child_index in range(num_children):
            ch = node.ptr.get_ch(child_index)
            if not ch.is_place() or ch.get_snode_grad_type() != gradient_type:
                return None
            field = ScalarField(Expr(ch.get_expr()))
            fields.append(field)
        value_type = _dense_host_copy_value_type(fields[0].dtype)
        value_size = _dense_value_type_size(value_type)
        if value_type is None or value_size == 0:
            return None
        shape = tuple(fields[0].shape)
        if len(shape) == 0:
            return None
        parent = fields[0].snode.parent()
        parent_key = (
            None
            if parent is None
            else (int(parent._snode_tree_id), int(parent._id))
        )
        if (
            parent is None
            or parent_key != node_key
            or fields[0].snode.parent(2) is not impl.root
        ):
            return None
        lane_count = len(fields)
        expected_stride = lane_count * value_size
        if (
            parent._cell_size_bytes != expected_stride
            or fields[0].snode._offset_bytes_in_parent_cell != 0
        ):
            return None
        for lane, field in enumerate(fields):
            snode = field.snode
            snode_parent = snode.parent()
            snode_parent_key = (
                None
                if snode_parent is None
                else (int(snode_parent._snode_tree_id), int(snode_parent._id))
            )
            if (
                field.dtype != fields[0].dtype
                or tuple(field.shape) != shape
                or snode_parent_key != node_key
                or snode.parent(2) is not impl.root
                or snode._offset_bytes_in_parent_cell != lane * value_size
            ):
                return None
        n = int(np.prod(shape, dtype=np.int64))
        return fields[0], value_type, n, lane_count

    def try_dense_native_clear_packed_node(node):
        clear_info = dense_packed_clear_info(node)
        if clear_info is None:
            return False
        field, value_type, n, lane_count = clear_info
        prog = impl.get_runtime().prog
        method = _dense_native_method_descriptor(prog, "fill_dense_field_packed")
        if method is None:
            return False
        try:
            method(prog, field.snode.ptr, value_type, 0, n, lane_count)
        except RuntimeError:
            return False
        return True

    def dense_clear_info(ch):
        field = ScalarField(Expr(ch.get_expr()))
        value_type = _dense_host_copy_value_type(field.dtype)
        if value_type is None:
            return None
        n = int(np.prod(field.shape, dtype=np.int64))
        return field, value_type, n

    def make_vulkan_native_clear_job(ch):
        if vulkan_batch_method_name is None:
            return None
        clear_info = dense_clear_info(ch)
        if clear_info is None:
            return None
        field, value_type, n = clear_info
        if not _dense_native_field_is_contiguous(field, value_type):
            return None
        return field, field.snode.ptr, value_type, n, ch.get_expr()

    def try_vulkan_native_clear_batch(jobs):
        if not jobs:
            return True
        method = getattr(impl.get_runtime().prog, vulkan_batch_method_name, None)
        if method is None:
            return False
        try:
            method(
                [job[1] for job in jobs],
                [job[2] for job in jobs],
                [job[3] for job in jobs],
            )
        except RuntimeError:
            return False
        return True

    def try_vulkan_native_clear_jobs(jobs):
        if not jobs:
            return []
        if try_vulkan_native_clear_batch(jobs):
            return []
        fallback_places = []
        for field, _, _, _, expr in jobs:
            if not try_dense_native_clear_field(field):
                fallback_places.append(expr)
        return fallback_places

    def flush_vulkan_jobs(jobs, places):
        if jobs:
            places.extend(try_vulkan_native_clear_jobs(jobs))
            jobs.clear()

    def visit(node):
        if try_dense_native_clear_packed_node(node):
            return
        places = []
        vulkan_jobs = []
        for _i in range(node.ptr.get_num_ch()):
            ch = node.ptr.get_ch(_i)
            if not ch.is_place():
                flush_vulkan_jobs(vulkan_jobs, places)
                visit(SNode(ch))
            else:
                if ch.get_snode_grad_type() == gradient_type:
                    vulkan_job = make_vulkan_native_clear_job(ch)
                    if vulkan_job is not None:
                        vulkan_jobs.append(vulkan_job)
                    elif not try_dense_native_clear_expr(ch.get_expr()):
                        places.append(ch.get_expr())

        flush_vulkan_jobs(vulkan_jobs, places)

        places = tuple(places)
        if places:
            from taichi_forge._kernels import clear_gradients  # pylint: disable=C0415

            clear_gradients(places)

    for root_fb in _snode.FieldsBuilder._finalized_roots():
        visit(root_fb)


def grad_replaced(func):
    """A decorator for python function to customize gradient with Taichi's autodiff
    system, e.g. `ti.ad.Tape()` and `kernel.grad()`.

    This decorator forces Taichi's autodiff system to use a user-defined gradient
    function for the decorated function. Its customized gradient must be decorated
    by :func:`~taichi_forge.ad.grad_for`.

    Args:
        fn (Callable): The python function to be decorated.

    Returns:
        Callable: The decorated function.

    Example::

        >>> @ti.kernel
        >>> def multiply(a: ti.float32):
        >>>     for I in ti.grouped(x):
        >>>         y[I] = x[I] * a
        >>>
        >>> @ti.kernel
        >>> def multiply_grad(a: ti.float32):
        >>>     for I in ti.grouped(x):
        >>>         x.grad[I] = y.grad[I] / a
        >>>
        >>> @ti.ad.grad_replaced
        >>> def foo(a):
        >>>     multiply(a)
        >>>
        >>> @ti.ad.grad_for(foo)
        >>> def foo_grad(a):
        >>>     multiply_grad(a)"""

    def decorated(*args, **kwargs):
        # TODO [#3025]: get rid of circular imports and move this to the top.
        runtime = impl.get_runtime()
        tape = runtime.recording_tape
        with runtime.suppress_grad_recording():
            if tape is None:
                func(*args, **kwargs)
                return
            start = len(tape.calls)
            tape.insert(decorated, args, kwargs)
            try:
                func(*args, **kwargs)
            except BaseException:
                tape._discard_calls_since(start)
                raise

    decorated.grad = None
    decorated.autodiff_mode = AutodiffMode.NONE
    return decorated


def grad_for(primal):
    """Generates a decorator to decorate `primal`'s customized gradient function.

    See :func:`~taichi_forge.lang.grad_replaced` for examples.

    Args:
        primal (Callable): The primal function, must be decorated by :func:`~taichi_forge.ad.grad_replaced`.

    Returns:
        Callable: The decorator used to decorate customized gradient function."""

    def decorator(func):
        def decorated(*args, **kwargs):
            func(*args, **kwargs)

        if not hasattr(primal, "grad"):
            raise RuntimeError(f"Primal function `{primal.__name__}` must be decorated by ti.ad.grad_replaced")
        if primal.grad is not None:
            raise RuntimeError(
                "Primal function must be a **python** function instead of a taichi kernel. Please wrap the taichi kernel in a @ti.ad.grad_replaced decorated python function instead."
            )
        primal.grad = decorated
        return decorated

    return decorator


def no_grad(func):
    """A decorator for python function to skip gradient calculation within Taichi's
    autodiff system, e.g. `ti.ad.Tape()` and `kernel.grad()`.
    This decorator forces Taichi's autodiff system to use an empty gradient function
    for the decorated function.

    Args:
        fn (Callable): The python function to be decorated.

    Returns:
        Callable: The decorated function.

    Example::

        >>> @ti.kernel
        >>> def multiply(a: ti.float32):
        >>>     for I in ti.grouped(x):
        >>>         y[I] = x[I] * a
        >>>
        >>> @ti.no_grad
        >>> def foo(a):
        >>>     multiply(a)"""

    decorated = grad_replaced(func)
    decorated._no_grad = True

    def placeholder(*args, **kwargs):
        return

    decorated.grad = placeholder
    decorated.autodiff_mode = AutodiffMode.NONE
    return decorated


class FwdMode:
    def __init__(self, loss, param, seed=None, clear_gradients=True):
        self.calls = []
        self.modes = []
        self.entered = False
        self.kernels_recovered = False
        self.runtime = impl.get_runtime()
        self.loss = loss
        self.param = param
        self.seed = seed
        self.clear_gradients = clear_gradients

    def __enter__(self):
        if self.entered:
            raise TaichiRuntimeError(
                "A ti.ad.FwdMode() instance can be entered only once."
            )
        submission_state = self.runtime._active_graph_submissions
        if submission_state > 0:
            raise TaichiRuntimeError(
                "Cannot enter ti.ad.FwdMode() while another Python thread has "
                "an active Graph.run() host submission. Wait for that "
                "submission to return before starting automatic differentiation."
            )
        if (
            submission_state < 0
            or self.runtime.target_tape is not None
            or self.runtime.fwd_mode_manager is not None
        ):
            raise TaichiRuntimeError(
                "Cannot enter ti.ad.FwdMode() while another automatic AD "
                "context is active or being initialized. Runtime AD state is global."
            )
        self.runtime._active_graph_submissions = -1
        try:
            return self._enter_impl()
        finally:
            self.runtime._active_graph_submissions = 0

    def _enter_impl(self):
        self.entered = True
        impl.get_runtime().materialize()
        if not isinstance(self.loss, list):
            self.loss = [self.loss]
        for ls in self.loss:
            assert isinstance(ls, ScalarField)

        # Currently we support only one N-D field as a group of parameters,
        # which is sufficient for computing Jacobian-vector product(Jvp).
        # For cases with multiple groups of parameters, it requires to run the forward ad multiple times,
        # which is out of scope of the current design for this interface.

        from taichi_forge.lang.matrix import MatrixField  # pylint: disable=C0415

        if isinstance(self.param, ScalarField):
            element_shape = ()
        elif isinstance(self.param, MatrixField):
            element_shape = (
                (self.param.n,)
                if self.param.ndim == 1
                else (self.param.n, self.param.m)
            )
            member_dtypes = tuple(
                ScalarField(member).dtype for member in self.param.vars
            )
            if any(dtype != member_dtypes[0] for dtype in member_dtypes[1:]):
                raise TaichiRuntimeError(
                    "ti.ad.FwdMode() requires a homogeneous VectorField/MatrixField parameter dtype"
                )
        else:
            raise TaichiRuntimeError(
                "ti.ad.FwdMode() param must be a ScalarField, VectorField, or MatrixField"
            )
        if self.param.dual is None:
            raise TaichiRuntimeError(
                "ti.ad.FwdMode() parameter has no dual storage; create it with needs_dual=True or ti.root.lazy_dual()"
            )

        seed_shape = tuple(self.param.shape) + element_shape
        parameter_count = prod(seed_shape) if seed_shape else 1

        if self.seed is None:
            if parameter_count == 1:
                # Compute the derivative respect to the first variable by default
                self.seed = [1.0]
            else:
                raise RuntimeError(
                    "`seed` is not set for non 0-D field, please specify."
                    " `seed` may be a flat sequence or an array shaped like the parameter field plus its element shape."
                    " E.g. Given a loss `loss = ti.field(float, shape=3)`, parameter `x = ti.field(float, shape=3)`"
                    "      seed = [0, 0, 1] indicates compute derivative respect to the third element of `x`."
                    "      seed = [1, 1, 1] indicates compute the sum of derivatives respect to all three element of `x`, i.e., Jacobian-vector product(Jvp) for each element in `loss`"
                )

        seed_array = np.asarray(self.seed, dtype=to_numpy_type(self.param.dtype))
        if seed_array.shape != seed_shape:
            if seed_array.ndim != 1 or seed_array.size != parameter_count:
                raise RuntimeError(
                    "ti.ad.FwdMode() seed shape mismatch: expected "
                    f"{seed_shape} or a flat sequence of length {parameter_count}, "
                    f"got {seed_array.shape}"
                )
            seed_array = seed_array.reshape(seed_shape)
        self._seed_array = np.ascontiguousarray(seed_array)

        # Clear gradients
        if self.clear_gradients:
            clear_all_gradients(gradient_type=SNodeGradType.DUAL)

        # Host seed order is field indices followed by row-major element
        # indices. MatrixField.from_numpy abstracts over AoS and SoA storage.
        if seed_shape:
            self.param.dual.from_numpy(self._seed_array)
        else:
            self.param.dual[None] = self._seed_array.item()

        # Attach the context manager to the runtime
        self.runtime.fwd_mode_manager = self

    def __exit__(self, _type, value, tb):
        self.runtime.fwd_mode_manager = None
        try:
            self.clear_seed()
        finally:
            self.recover_kernels()

    def insert(self, func):
        if func.autodiff_mode not in (
            AutodiffMode.NONE,
            AutodiffMode.FORWARD,
        ):
            raise TaichiRuntimeError(
                "ti.ad.FwdMode() can transform only primal kernels; "
                "forward-on-reverse automatic differentiation is not supported."
            )
        self.modes.append(func.autodiff_mode)
        func.autodiff_mode = AutodiffMode.FORWARD
        self.calls.append((func))

    def recover_kernels(self):
        assert self.entered, "Before recover the kernels, fwd mode manager must be entered."
        for calls, mode in zip(reversed(self.calls), reversed(self.modes)):
            calls.autodiff_mode = mode
        self.kernels_recovered = True

    def clear_seed(self):
        self.param.dual.fill(0)


__all__ = [
    "FwdMode",
    "Tape",
    "clear_all_gradients",
    "grad_for",
    "grad_replaced",
    "no_grad",
]
