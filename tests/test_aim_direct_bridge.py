# Copyright (C) 2026 Eric Brown
# type: ignore
import ctypes

from slowquant.aim.direct_bridge import (
    AIM_DIRECT_DEFAULT,
    AimAtomResult,
    AimCPSearchReport,
    has_direct_libaim,
    is_aim_direct_enabled,
)


def test_aim_direct_off_by_default(monkeypatch) -> None:
    """Verify AIM_DIRECT defaults to OFF without side effects."""
    monkeypatch.delenv("SLOWQUANT_AIM_DIRECT", raising=False)
    assert AIM_DIRECT_DEFAULT is False
    assert is_aim_direct_enabled() is False
    assert has_direct_libaim() is False
    assert ctypes.sizeof(AimAtomResult) > 0
    assert ctypes.sizeof(AimCPSearchReport) > 0
