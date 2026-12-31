"""Independent v1 input identity and byte-limit checks for GROUND_IMPACT_BOUNCE."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any, cast

import pytest

from shared.python.swing_sim.ground import (
    GroundSimulationRequest,
    RepeatedBounceRequest,
    repeated_bounce_request_from_json,
    repeated_bounce_request_to_dict,
)

from ._support import _request
from .test_golden_parity import FIXTURE


def test_joint_identity_binds_only_the_documented_v1_inputs() -> None:
    """Combine the public request digest with an exact binary fraction."""
    golden = json.loads(FIXTURE.read_text(encoding="utf-8"))
    ground = GroundSimulationRequest.from_dict(golden["request"])
    digest = golden["request_sha256"]
    inputs = {
        "capture_speed_m_s": 0.125,
        "ground_request_sha256": digest,
        "model_id": "tools-ground-impact-bounce",
        "model_version": "1.0.0",
        "schema_version": "ground-repeated-bounce-request/v1",
    }
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()
    request = RepeatedBounceRequest(ground, capture_speed_m_s=0.125)
    assert request.ground_request_sha256 == digest
    assert request.execution_input_sha256 == hashlib.sha256(canonical).hexdigest()
    assert repeated_bounce_request_from_json(request.to_json()) == request
    changed = request.to_dict()
    changed["ground_request"]["ball_mass_kg"] += 0.001
    with pytest.raises(ValueError, match="(ground_request|execution_input)_sha256"):
        RepeatedBounceRequest.from_dict(changed)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("ground_request", [], "ground_request.*object"),
        ("ground_request_sha256", "A" * 64, "ground_request_sha256.*lowercase"),
        ("execution_input_sha256", "0" * 63, "execution_input_sha256.*64"),
        ("capture_speed_m_s", False, "capture_speed_m_s.*finite"),
        ("capture_speed_m_s", 0, "capture_speed_m_s.*at least"),
        ("capture_speed_m_s", 9e-12, "capture_speed_m_s.*at least"),
        ("gravity_m_s2", [0, -9.8, 0], "fields"),
    ],
)
def test_invalid_input_fails_before_identity_matching(
    field: str, value: object, error: str
) -> None:
    """The envelope has one positive setting and no gravity override."""
    data = RepeatedBounceRequest(_request()).to_dict()
    data[field] = value
    with pytest.raises(ValueError, match=error):
        RepeatedBounceRequest.from_dict(data)


def test_distinguish_ground_record_envelope_and_utf8_text() -> None:
    """Do not infer a record, a capture threshold, or a byte encoding."""
    ground = _request()
    with pytest.raises(ValueError, match="exact GroundSimulationRequest"):
        RepeatedBounceRequest(cast(Any, ground.to_dict()))
    with pytest.raises(TypeError, match="exact request record"):
        repeated_bounce_request_to_dict(cast(Any, ground))
    with pytest.raises(TypeError, match="text"):
        repeated_bounce_request_from_json(cast(Any, b"{}"))
    payload = RepeatedBounceRequest(ground).to_dict()
    del payload["capture_speed_m_s"]
    with pytest.raises(ValueError, match="fields"):
        RepeatedBounceRequest.from_dict(payload)


def test_utf8_limit_is_inclusive_in_both_directions() -> None:
    """One extra ASCII byte breaks the 1 MiB limit despite fewer characters."""
    limit = 1 << 20
    ground = _request()

    def envelope(revision: str) -> RepeatedBounceRequest:
        provenance = replace(ground.provenance, source_revision=revision)
        return RepeatedBounceRequest(replace(ground, provenance=provenance))

    # The revision appears once. Both dependent hex digests have fixed lengths.
    remaining = limit - len(envelope("x").to_json().encode()) + 1
    revision = "é" * (remaining // 2) + "x" * (remaining % 2)
    request = envelope(revision)
    text = request.to_json()
    assert len(text) < limit and len(text.encode()) == limit
    assert repeated_bounce_request_from_json(text) == request
    with pytest.raises(ValueError, match="maximum wire size"):
        repeated_bounce_request_from_json(text + " ")
    with pytest.raises(ValueError, match="maximum wire size"):
        envelope(revision + "x").to_json()
