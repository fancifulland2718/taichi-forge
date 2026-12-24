"""Lifecycle arithmetic and observational metrics must not change selection."""

from types import SimpleNamespace
import json

import pytest

from taichi_forge.graph._reporting._report_costs import (
    _cost_evidence,
    _cost_observations,
    _cost_profiles,
    _cost_provenance,
    _separate_cost_metrics,
)
from taichi_forge.graph._reuse import GraphEvaluationContract
from taichi_forge.graph._reporting._report_measurements import (
    _metric_definitions,
    _measurement_definitions,
    _measurement_markdown,
)


_PROFILE = {
    "scope": "end_to_end",
    "unit": "ms",
    "setup": "prepare",
    "first": "first_ms",
    "steady": "steady_ms",
    "amortization_model": "setup_plus_first_plus_remaining_steady",
}


def test_metric_definitions_preserve_scope_and_do_not_infer_device_time_from_names():
    declaration = {
        "unit": "us",
        "scope": "device_event_elapsed_including_idle_gaps",
        "source": "CUDA events",
        "interval": "after warmup; 64 replays / 64",
        "synchronization": "after interval",
    }
    contract = GraphEvaluationContract({"metric_definitions": {"device_us": declaration}})
    definitions = _metric_definitions(contract, {})
    measured = _measurement_definitions(("device_us", "gpu_time", "missing_bytes"), definitions)
    assert measured["device_us"]["declaration"] == declaration
    assert measured["gpu_time"]["status"] == "undeclared"
    assert measured["missing_bytes"]["declaration"] is None
    before = json.dumps(measured, sort_keys=True)
    markdown = "\n".join(_measurement_markdown(({"measurement": {"metric_definitions": measured}},)))
    assert "including_idle_gaps" in markdown and "not the sum or union" in markdown
    assert "| gpu_time | undeclared |" in markdown
    assert json.dumps(measured, sort_keys=True) == before
    assert _measurement_markdown(({"measurement": {}},)) == []
    assert _metric_definitions(None, {}) == {}
    for field in ("unit", "scope", "source", "interval"):
        with pytest.raises(ValueError, match=field):
            _metric_definitions(
                GraphEvaluationContract({"metric_definitions": {"device_us": {**declaration, field: ""}}}), {}
            )
    with pytest.raises(ValueError, match="conflicting units"):
        _metric_definitions(contract, {"time": {"unit": "ms", "steady": "device_us"}})
    changed = GraphEvaluationContract(
        {"metric_definitions": {"device_us": {**declaration, "scope": "kernel_active_sum"}}}
    )
    assert changed.evaluation_contract_id != contract.evaluation_contract_id


def _candidate(name="candidate", **changes):
    return SimpleNamespace(
        recipe_id=name, stage_index=2, fidelity_name="full", complete=True, feasible=True, **changes
    )


def _samples(values, *, stage=2, fidelity="full", failed=False):
    return [
        dict(
            stage_index=stage,
            fidelity_name=fidelity,
            trial_failed=failed,
            cleanup_status="complete",
            metrics=dict(zip(("prepare", "first_ms", "steady_ms"), row)),
        )
        for row in values
    ]


def test_declared_costs_are_optional_observations_without_removing_objectives_or_unknown_metrics():
    profiles = _cost_profiles(GraphEvaluationContract({"cost_profiles": {"wall": _PROFILE}}))
    raw = {"prepare": 31.0, "first_ms": None, "steady_ms": 5.0, "score": 2.0, "undeclared": 4.0}
    measured = _separate_cost_metrics(raw, profiles, {"score", "steady_ms"})
    assert measured == {"score": 2.0, "steady_ms": 5.0, "undeclared": 4.0}
    assert measured.cost_metrics == {"prepare": 31.0, "steady_ms": 5.0}
    assert raw["first_ms"] is None  # Never mutate the caller's dictionary.
    assert _separate_cost_metrics(raw, {}, {"score"}) is raw
    for invalid in (-1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cost metric"):
            _separate_cost_metrics({"prepare": invalid}, profiles, {"score"})
    with pytest.raises(ValueError, match="cost metric"):
        _separate_cost_metrics(raw, profiles, {"first_ms"})
    with pytest.raises(ValueError, match="conflicting units"):
        _cost_profiles(
            GraphEvaluationContract({"cost_profiles": {"wall": _PROFILE, "other": {**_PROFILE, "unit": "ns"}}})
        )
    with pytest.raises(ValueError, match="different phases"):
        _cost_profiles(GraphEvaluationContract({"cost_profiles": {"wall": {**_PROFILE, "first": "prepare"}}}))


def test_cost_provenance_retains_failed_records_and_scales_without_an_aggregate_wire_value():
    from compileiq.forge_support import TrialCleanupV2, TrialFailureV2, TrialOutcomeV2

    metrics = {f"phase-{index:03d}": float(index) for index in range(128)}
    provenance = _cost_provenance(metrics)
    assert all(len(value.encode("utf-8")) < 4096 for value in provenance.values())
    outcome = TrialOutcomeV2(
        metrics={},
        planned_physical_id="plan",
        provenance=provenance,
        cleanup=TrialCleanupV2(status="complete", released_resources=True, detail_code="released"),
        failure=TrialFailureV2(category="objective", code="failure", message="fixture", retryable=False),
    )
    request = dict(
        recipe_id="recipe", measurement_key="key", observation_index=1, stage_index=0, fidelity_name="coarse"
    )
    record = {"request": request, "outcome": outcome.model_dump()}
    legacy = {"request": request, "outcome": {**record["outcome"], "provenance": {}}}
    (observation,) = _cost_observations((legacy, record))["recipe"]
    assert observation["trial_failed"]
    assert observation["metrics"] == metrics


def test_break_even_counts_first_execution_once_and_keeps_extrema_separate_from_medians():
    baseline, candidate = _candidate("baseline"), _candidate()
    observations = {
        "baseline": _samples(((1, 2, 10), (1, 2, 12))),
        "candidate": _samples(((31, 2, 5), (31, 2, 7))),
    }
    evidence = _cost_evidence(candidate, baseline, {"wall": _PROFILE}, observations)["wall"]
    result = evidence["break_even"]
    assert result["median_estimate_executions"] == 7
    assert result["observed_range_bound_executions"] == 11
    assert not result["single_observation"]
    assert not result["observed_steady_ranges_overlap"]
    assert evidence["baseline_phases"]["steady"]["median"] == 11
    assert result["extra_cold_equivalent_steady_executions"] == 5
    assert result["additional_warm_executions"] == 6
    # At six executions candidate is still slower; at seven they tie.
    assert 31 + 2 + 5 * 6 > 1 + 2 + 5 * 11
    assert 31 + 2 + 6 * 6 == 1 + 2 + 6 * 11


def test_cost_sources_are_projected_without_inferring_a_clock_or_adding_objectives():
    definitions = {"prepare": {"source": "perf_counter", "scope": "cold", "unit": "ms", "interval": "prepare"}}
    evidence = _cost_evidence(_candidate(), None, {"wall": _PROFILE}, {}, definitions)["wall"]
    assert evidence["measurement_definitions"]["prepare"]["declaration"] == definitions["prepare"]
    assert evidence["measurement_definitions"]["steady_ms"]["status"] == "undeclared"
    assert evidence["phases"]["steady"] is None


def test_search_ledger_keeps_failed_unselected_and_prior_trials_without_summing_overlaps():
    from taichi_forge.graph._reporting._report_costs import _search_cost_ledger, _search_cost_markdown
    from taichi_forge.graph._control_flow._trial_observations import _PROVENANCE_KEY

    def record(recipe, index, failed, timings):
        return {
            "request": dict(
                recipe_id=recipe,
                measurement_key=str(index),
                observation_index=index,
                stage_index=0,
                fidelity_name="full",
            ),
            "outcome": dict(
                failure={} if failed else None,
                cleanup={"status": "complete"},
                provenance={} if timings is None else {_PROVENANCE_KEY: json.dumps({"host_wall_seconds": timings})},
            ),
        }

    records = [
        record("baseline", 0, False, {"materialization": 0.5, "evaluator": 1.0}),
        record("rejected", 1, True, {"materialization": 0.75}),
        record("winner", 2, False, {"materialization": 0.25, "evaluator": 0.25}),
        record("legacy", 3, True, None),
    ]
    annotation = {
        "recipe_id": "winner",
        "cost_profiles": {
            "wall": {"scope": "one_complete_graph_replay", "unit": "ms", "phases": {"steady": {"median": 2.0}}}
        },
    }
    options = dict(
        selected_recipe_id="winner",
        construction_seconds=1.0,
        run_seconds=3.0,
        generated_recipe_count=5,
        annotations=[annotation],
    )
    ledger = _search_cost_ledger(records, prior_record_count=0, **options)
    assert ledger["invocation"]["total_seconds"] == 4.0
    assert ledger["history"]["whole_search_host_seconds"] == 4.0
    assert ledger["history"]["failed_count"] == 2
    assert ledger["history"]["generated_recipe_count"] == 5
    assert ledger["trials_by_recipe"]["rejected"]["host_phase_seconds"]["evaluator"]["observed_subtotal"] is None
    assert ledger["trials_by_recipe"]["legacy"]["missing_boundary_count"] == 1
    assert not ledger["trials_by_recipe"]["baseline"]["selected"]
    assert ledger["equivalent_selected_steady_executions"]["wall"]["executions"] == 2000
    assert not ledger["equivalent_selected_steady_executions"]["wall"]["is_break_even"]
    resumed = _search_cost_ledger(records, prior_record_count=2, **options)
    assert resumed["history"]["whole_search_host_seconds"] is None
    assert resumed["history"]["current_record_count"] == 2
    assert "not extra costs to add" in "\n".join(_search_cost_markdown(resumed))


@pytest.mark.parametrize(
    "case, expected",
    (
        ("negative", "no_positive_steady_saving"),
        ("missing", "missing_measurements"),
        ("failed", "missing_measurements"),
        ("stage", "incomparable_stage_or_fidelity"),
        ("incomplete", "incomplete_trials"),
        ("infeasible", "infeasible_evidence"),
        ("overflow", "arithmetic_out_of_range"),
        ("unrequested", "not_requested"),
    ),
)
def test_break_even_does_not_invent_usable_savings(case, expected):
    baseline, candidate = _candidate("baseline"), _candidate()
    profile = dict(_PROFILE)
    observations = {"baseline": _samples(((1, 2, 10),)), "candidate": _samples(((31, 2, 5),))}
    if case == "negative":
        observations["candidate"][0]["metrics"]["steady_ms"] = 20
    elif case == "missing":
        observations["candidate"][0]["metrics"].pop("prepare")
    elif case == "failed":
        observations["baseline"][0]["trial_failed"] = True
    elif case == "stage":
        baseline.stage_index = 1
        observations["baseline"][0]["stage_index"] = 1
    elif case == "incomplete":
        candidate.complete = False
    elif case == "infeasible":
        baseline.feasible = False
    elif case == "overflow":
        observations["candidate"][0]["metrics"].update(prepare=1.7e308, first_ms=1.7e308)
    else:
        profile.pop("amortization_model")
    result = _cost_evidence(candidate, baseline, {"wall": profile}, observations)["wall"]["break_even"]
    assert result["status"] == expected
    assert result["median_estimate_executions"] is None


def test_overlap_and_single_samples_are_reported_not_converted_to_an_adoption_gate():
    from taichi_forge.graph._reporting._report_context import _cost_markdown

    observations = {"baseline": _samples(((1, 2, 7), (1, 2, 13))), "candidate": _samples(((31, 2, 8),))}
    result = _cost_evidence(_candidate(), _candidate("baseline"), {"wall": _PROFILE}, observations)["wall"][
        "break_even"
    ]
    assert result["median_estimate_executions"] == 16
    assert result["observed_range_bound_executions"] is None
    assert result["observed_steady_ranges_overlap"]
    assert result["single_observation"]
    evidence = _cost_evidence(_candidate(), _candidate("baseline"), {"wall": _PROFILE}, observations)
    markdown = "\n".join(_cost_markdown(({"recipe_id": "candidate", "cost_profiles": evidence},)))
    assert "16 (median model estimate); observed ranges overlap; single-sample phase" in markdown


def test_human_context_keeps_unknown_provider_fields_and_groups_equal_physical_tasks():
    from taichi_forge.graph._reporting._report_context import _context_markdown

    context = {
        "workload": None,
        "evaluation": None,
        "backend": None,
        "forge_compile_provenance": {},
        "semantic_provider_sources": [{"semantics": {"accumulation": "modular_i32"}}],
    }
    annotations = [
        {
            "recipe_id": "recipe",
            "frozen_fragments": [
                {
                    "fragment_key": "external",
                    "provider_namespace": "application.provider",
                    "provider_metadata": {"application_layout": "packed"},
                    "physical_tasks": [
                        {"task_id": "first", "physical": {"unknown_provider_field": "retained"}},
                        {"task_id": "second", "physical": {"unknown_provider_field": "retained"}},
                    ],
                }
            ],
        }
    ]
    before = json.dumps(annotations, sort_keys=True)
    markdown = "\n".join(_context_markdown(context, annotations))
    assert '"application_layout": "packed"' in markdown
    assert markdown.count('"unknown_provider_field": "retained"') == 1
    assert '"task_count": 2' in markdown
    assert '"accumulation": "modular_i32"' in markdown
    assert json.dumps(annotations, sort_keys=True) == before


def test_provider_preparation_rendering_preserves_scope_without_inventing_lifecycle_costs():
    from taichi_forge.graph._reporting._report_context import _cost_markdown, _provider_preparation_markdown

    observation = {
        "host_setup_seconds": 0.0125,
        "workspace_bytes": 4096,
        "measurement_scope": "application_specific_cached_preparation",
        "shared_initialization": "not_separated",
        "unknown_provider_fact": {"retained": True},
    }
    annotations = [
        {"recipe_id": "baseline"},
        {
            "recipe_id": "candidate",
            "provider_claims": [
                {
                    "source": "provider_declared_not_measured",
                    "provider_namespace": "application.provider",
                    "fragment_key": "external",
                    "claims": {"preparation_observation": observation},
                },
                {"claims": "legacy description"},
                {"claims": {"preparation_observation": None}},
            ],
        },
    ]
    before = json.dumps(annotations, sort_keys=True)
    lines = _provider_preparation_markdown(annotations)
    opening = lines.index("```json")
    rendered = json.loads("\n".join(lines[opening + 1 : lines.index("```", opening + 1)]))
    assert rendered == [
        {
            "recipe_id": "candidate",
            "provider_namespace": "application.provider",
            "fragment_key": "external",
            "source": "provider_declared_not_measured",
            "preparation_observation": observation,
        }
    ]
    assert json.dumps(annotations, sort_keys=True) == before
    assert _provider_preparation_markdown(annotations[:1]) == []
    assert _cost_markdown(annotations) == []
    markdown = "\n".join(lines)
    assert "Missing phases and baseline observations are unavailable, not zero" in markdown
    assert "Do not sum these times or workspaces" in markdown
    assert "not CompileIQ trial measurements" in markdown
