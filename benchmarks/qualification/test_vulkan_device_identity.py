"""Host-only checks for the physical-device evidence used by qualification."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.qualification import runtime_common as common


AMD = "00000000-7300-0000-0000-000000000000"
OTHER = "00112233445566778899aabbccddeeff"


def identity(monkeypatch, actual, expected, *, index=0, ambiguous=False):
    monkeypatch.setenv("TI_VISIBLE_DEVICE", "0")
    if expected is None:
        monkeypatch.delenv("TI_VULKAN_EXPECTED_UUID", raising=False)
    else:
        monkeypatch.setenv("TI_VULKAN_EXPECTED_UUID", expected)
    device = dict(device_name="Same model", device_uuid=actual, selected_device_index=index,
                  ambiguous_device_uuid=ambiguous)
    ti = SimpleNamespace(tools=SimpleNamespace(vulkan_runtime_diagnostics=lambda: {"device": device}))
    return common.runtime_device_identity(ti, "vulkan")


def test_single_nvidia_row_is_not_vulkan_binding_evidence(monkeypatch):
    snapshot = Mock(return_value=[dict(index="0", name="NVIDIA", uuid="GPU-" + OTHER)])
    monkeypatch.setattr(common, "gpu_snapshot", snapshot)
    result = identity(monkeypatch, AMD, OTHER)
    assert result["device_identified"] and not result["binding_verified"]
    assert result["verification"] == "target_uuid_mismatch"
    snapshot.assert_not_called()


def test_target_is_independent_of_name_index_and_process_agreement(monkeypatch):
    monkeypatch.setattr(common, "gpu_snapshot", Mock(side_effect=AssertionError("unexpected NVIDIA probe")))
    unbound = identity(monkeypatch, AMD, None)
    verified = identity(monkeypatch, AMD, AMD, index=1)
    mismatch = identity(monkeypatch, OTHER, AMD)
    assert unbound["adapter_tag"] == verified["adapter_tag"] != mismatch["adapter_tag"]
    assert unbound["device_identified"] and not unbound["binding_verified"]
    assert verified["binding_verified"] and not mismatch["binding_verified"]


@pytest.mark.parametrize("value", [None, "", "0" * 32, "not-a-uuid", bytes(16), b"x"])
def test_unusable_uuid_cannot_identify_an_adapter(monkeypatch, value):
    result = identity(monkeypatch, value, AMD)
    assert not result["binding_verified"] and not result["device_identified"]
    assert result["adapter_tag"] is None


def test_ambiguous_and_malformed_targets(monkeypatch):
    ambiguous = identity(monkeypatch, AMD, AMD, ambiguous=True)
    assert ambiguous["verification"] == "ambiguous_runtime_uuid"
    assert ambiguous["adapter_tag"] is None and not ambiguous["binding_verified"]
    assert identity(monkeypatch, AMD, "0" * 32)["verification"] == "invalid_expected_uuid"


def test_offline_audit_requires_target_evidence(monkeypatch):
    row = dict(backend="vulkan", device_identity={"binding_verified": True})
    assert not common.verified_device_binding(row)
    row["device_identity"] = identity(monkeypatch, AMD, AMD)
    assert common.verified_device_binding(row)
    row["device_identity"]["runtime_uuid"] = OTHER
    assert not common.verified_device_binding(row)
