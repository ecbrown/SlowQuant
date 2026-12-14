# Copyright (C) 2026 Eric Brown
"""AIM-WFX-3.0 and canonical AIM HDF5 export utilities for SlowQuant."""

from slowquant.aim.direct_bridge import (
    AIM_DIRECT_DEFAULT,
    build_aim_direct,
    has_direct_libaim,
    is_aim_direct_enabled,
    run_aim_direct,
)
from slowquant.aim.h5_exporter import (
    AIMH5_CANONICAL_GROUPS,
    AIMH5_FORMAT,
    AIMH5_FORMAT_VERSION,
    read_aimh5_summary,
    write_aimh5,
)
from slowquant.aim.wfx_exporter import (
    AIM_WFX_VERSION,
    PGA_WFX_GENERATOR,
    PGA_WFX_VERSION,
    compute_raw_primitive_overlap,
    extract_wavefunction_payload,
    keith_type_to_lxyz,
    lxyz_to_keith_type,
    maybe_export_aim_from_env,
    read_wfx,
    unfold_slowquant_to_raw_primitives,
    verify_wfx_orthonormality,
    write_wfx,
)

__all__ = [
    "AIMH5_CANONICAL_GROUPS",
    "AIMH5_FORMAT",
    "AIMH5_FORMAT_VERSION",
    "AIM_DIRECT_DEFAULT",
    "AIM_WFX_VERSION",
    "PGA_WFX_GENERATOR",
    "PGA_WFX_VERSION",
    "build_aim_direct",
    "compute_raw_primitive_overlap",
    "extract_wavefunction_payload",
    "has_direct_libaim",
    "is_aim_direct_enabled",
    "keith_type_to_lxyz",
    "lxyz_to_keith_type",
    "maybe_export_aim_from_env",
    "read_aimh5_summary",
    "read_wfx",
    "run_aim_direct",
    "unfold_slowquant_to_raw_primitives",
    "verify_wfx_orthonormality",
    "write_aimh5",
    "write_wfx",
]
