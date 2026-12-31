"""Regional variation contracts using local callbacks and synthetic records."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import pytest

from rate_of_closure.application.regional_ground_job_preparation import (
    RegionalGroundJobPreparationProfile,
    prepare_regional_ground_execution_job,
    require_prepared_job_matches_request,
)
from rate_of_closure.variation.regional_ground_variation import (
    GROUND_ROLLING_RESISTANCE_KEY,
    INPUT_ROLLING_RESISTANCE_KEY,
    GroundRegionalVariationCancelled,
    GroundRegionalVariationFailed,
    GroundRegionalVariationHooks,
    GroundRegionalVariationProgress,
    GroundRegionalVariationTrial,
    run_regional_ground_variation,
)
from rate_of_closure.variation.regional_ground_variation import (
    GroundRegionalVariationFailureStage as Stage,
)
from rate_of_closure.variation.regional_ground_variation_execution import (
    CompleteBatchExecution,
    execute_complete_batch,
)
from shared.python.swing_sim.flight import FlightGroundTransferError, WindScenario
from shared.python.swing_sim.ground import (
    GroundUnavailableFieldId,
    GroundUnavailableReason,
    RegionalGroundExecutionOptions,
)
from shared.python.swing_sim.ground.regional_plan_records import (
    regional_plan_request_sha256,
)
from shared.python.swing_sim.variation.execution_metadata import plan_sha256
from tests.rate_of_closure.test_regional_ground_execution_result import (
    _job as golden_job,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_missing_contact_keeps_sampled_inputs_and_trial_provenance() -> None:
    """A missing endpoint must retain the exact input that produced the row."""
    request = golden_job().variation_request
    trials: list[GroundRegionalVariationTrial] = []
    progress: list[GroundRegionalVariationProgress] = []

    def no_contact(trial: GroundRegionalVariationTrial) -> FlightGroundTransferError:
        trials.append(trial)
        return FlightGroundTransferError(
            "no contact",
            GroundUnavailableFieldId.PHYSICAL_CONTACT_BRACKET,
            GroundUnavailableReason.NO_PHYSICAL_CONTACT,
        )

    hooks = GroundRegionalVariationHooks(progress_callback=progress.append)
    dataset = run_regional_ground_variation(request, no_contact, hooks)
    count = request.plan.n_runs
    assert progress == [
        GroundRegionalVariationProgress(i + 1, count) for i in range(count)
    ]
    assert len(dataset.rows) == count
    assert dataset.provenance.source_provenance == request.source_provenance
    plan_digest = plan_sha256(request.plan)
    variable = dataset.variables[0]
    assert (variable.key, variable.unit) == (INPUT_ROLLING_RESISTANCE_KEY, "1")
    for row, trial in zip(dataset.rows, trials, strict=True):
        assert row.cohort == "unavailable"
        assert row.values["metric.total_distance"] is None
        assert (
            row.values[variable.key]
            == trial.sampled_values[GROUND_ROLLING_RESISTANCE_KEY]
        )
        attrs = row.attributes
        assert attrs is not None
        assert attrs["transfer_reason"] == "no_physical_contact"
        assert attrs["variation_seed"] == str(request.plan.seed)
        assert attrs["variation_trial_index"] == str(trial.trial_index)
        assert attrs["variation_input_sha256"] == trial.input_sha256
        assert attrs["variation_plan_sha256"] == plan_digest
        assert attrs["variation_regional_plan_sha256"] == regional_plan_request_sha256(
            trial.regional_plan
        )
    trials.clear()
    assert run_regional_ground_variation(request, no_contact) == dataset
    assert len(trials) == count


@pytest.mark.parametrize(
    ("cancel_at", "executed", "accepted"),
    [("start", 0, 0), ("validation", 1, 0), ("progress", 1, 1)],
)
def test_cancellation_never_publishes_even_after_final_progress(
    cancel_at: str, executed: int, accepted: int
) -> None:
    """Distinguish cancellation before evaluation, in flight and before publication."""
    execute = Mock(return_value=12)
    validate = Mock(return_value=12)
    publish = Mock()
    progress = Mock()

    def cancelled() -> bool:
        if cancel_at == "start":
            return True
        return validate.called if cancel_at == "validation" else progress.called

    hooks = GroundRegionalVariationHooks(progress, cancelled)
    batch = CompleteBatchExecution((1,), execute, validate, publish)
    with pytest.raises(GroundRegionalVariationCancelled) as caught:
        execute_complete_batch(batch, hooks)
    assert (caught.value.completed, caught.value.total) == (accepted, 1)
    assert execute.call_count == executed
    assert validate.call_count == executed
    assert progress.call_count == accepted
    publish.assert_not_called()


@pytest.mark.parametrize(
    ("stage", "accepted"),
    [
        (Stage.CANCELLATION_CALLBACK, 0),
        (Stage.EXECUTOR, 1),
        (Stage.VALIDATION, 1),
        (Stage.PROGRESS_CALLBACK, 1),
        (Stage.PUBLICATION, 2),
    ],
)
def test_terminal_failure_counts_only_validated_trials(
    stage: Stage, accepted: int
) -> None:
    """Retain the original cause and discard partial results at every boundary."""
    error = ArithmeticError("synthetic failure")
    execute = Mock(side_effect=[10, error if stage is Stage.EXECUTOR else 20])
    validate = Mock(side_effect=[1, error if stage is Stage.VALIDATION else 2])
    publish = Mock(side_effect=error)
    progress = Mock(side_effect=error if stage is Stage.PROGRESS_CALLBACK else None)
    cancel = Mock(return_value=1 if stage is Stage.CANCELLATION_CALLBACK else False)
    batch = CompleteBatchExecution((1, 2), execute, validate, publish)
    with pytest.raises(GroundRegionalVariationFailed) as caught:
        execute_complete_batch(batch, GroundRegionalVariationHooks(progress, cancel))
    failure = caught.value
    assert (failure.stage, failure.completed, failure.total) == (stage, accepted, 2)
    if stage is Stage.CANCELLATION_CALLBACK:
        assert isinstance(failure.__cause__, TypeError)
        execute.assert_not_called()
    else:
        assert failure.__cause__ is error
    if stage is Stage.PUBLICATION:
        publish.assert_called_once_with((1, 2))
    else:
        publish.assert_not_called()


def test_preparation_profiles_cannot_retain_runtime_callbacks() -> None:
    """Only immutable, callback-free regional options belong in a profile."""
    invalid: Any = {}
    with pytest.raises(TypeError, match="regional_execution_options"):
        RegionalGroundJobPreparationProfile(regional_execution_options=invalid)
    options = RegionalGroundExecutionOptions(is_cancelled=lambda: False)
    with pytest.raises(ValueError, match="cancellation callback"):
        RegionalGroundJobPreparationProfile(regional_execution_options=options)


@pytest.mark.parametrize("field", ["launch", "variation_request", "profile"])
def test_preparation_rejects_raw_editor_values(field: str) -> None:
    """Reject raw fields before flight qualification."""
    source = golden_job()
    arguments: dict[str, Any] = {
        "job_id": source.job_id,
        "launch": source.launch.launch,
        "variation_request": source.variation_request,
    }
    arguments[field] = {}
    with pytest.raises(TypeError, match=field):
        prepare_regional_ground_execution_job(**arguments)


def test_preparation_requires_resolved_wind_and_the_registered_model() -> None:
    """Local validation must stop before evaluating an unsupported launch."""
    source = golden_job()
    launch = source.launch.launch
    scenario = WindScenario.from_meteorological(2.0, 90.0)
    with pytest.raises(ValueError, match="resolved constant wind"):
        prepare_regional_ground_execution_job(
            job_id=source.job_id,
            launch=replace(launch, wind_scenario=scenario),
            variation_request=source.variation_request,
        )
    with pytest.raises(ValueError, match="flight model"):
        prepare_regional_ground_execution_job(
            job_id=source.job_id,
            launch=launch,
            variation_request=source.variation_request,
            profile=RegionalGroundJobPreparationProfile(model_id="unregistered"),
        )


def test_prepared_record_must_bind_both_launch_and_variation_request() -> None:
    """An unchanged job ID alone cannot authorize different editor inputs."""
    job = golden_job()
    launch = job.launch.launch
    request = job.variation_request
    expected: dict[str, Any] = {
        "job_id": job.job_id,
        "launch": launch,
        "variation_request": request,
    }
    assert require_prepared_job_matches_request(job, **expected) is job
    invalid: Any = job.job_id
    with pytest.raises(TypeError, match="RegionalGroundExecutionJob"):
        require_prepared_job_matches_request(invalid, **expected)
    with pytest.raises(ValueError, match="prepared launch"):
        require_prepared_job_matches_request(
            job, **(expected | {"launch": replace(launch, ball_speed=12.0)})
        )
    with pytest.raises(ValueError, match="prepared variation request"):
        require_prepared_job_matches_request(
            job,
            **(expected | {"variation_request": replace(request, result_id="other")}),
        )
