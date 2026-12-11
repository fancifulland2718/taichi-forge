#!/usr/bin/env bash
# Run from a checkout with the released Forge wheels and pytest dependencies.
set -euo pipefail
cd "$(dirname "$0")/../.."
# The standalone AOT child uses -S. It needs the installed runtime and the
# repository's test helpers on its explicit path, but does not import the DSL.
export PYTHONPATH="$PWD:$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export TI_WANTED_ARCHS=cpu
export TI_ENABLE_VERSION_CHECK=0
export TI_OFFLINE_CACHE=0

python opt_doc/ad_composition_cpu/gather.py
python opt_doc/ad_composition_cpu/spring.py
python opt_doc/ad_composition_cpu/mechanism_cpu.py
python -m pytest -q -p no:cacheprovider \
    tests/python/test_customized_grad.py \
    tests/python/test_native_primitive_autodiff.py::test_transform_cpu_native_tape_gradients_ndarray \
    tests/python/test_native_primitive_autodiff.py::test_gather_cpu_native_tape_gradients_ndarray \
    tests/python/test_ad_suppressed_kernel_mode.py \
    tests/python/test_graph_dense_field_numerics.py::test_graph_rejects_active_reverse_and_forward_ad \
    tests/python/test_graph_dense_field_numerics.py::test_explicit_grad_kernel_graph_runs_outside_tape \
    tests/python/test_experimental_rectangular_operator.py::test_rectangular_kernel_explicit_adjoint_update_and_qualification \
    tests/python/test_experimental_rectangular_operator.py::test_rectangular_kernel_without_adjoint_fails_closed \
    tests/python/test_graph.py::test_nested_structured_if_reports_selected_branch_and_clears_stale_report \
    tests/python/test_aot_pinned_operator.py::test_aot_pinned_operator_generation_and_adjoint \
    tests/python/test_aot_autodiff_export.py \
    tests/python/test_aot_mixed_gradient_bindings.py \
    tests/python/test_aot_solve_plan.py::test_aot_solve_plan_terminal_edges_and_downstream_gradient
