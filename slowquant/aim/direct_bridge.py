# Copyright (C) 2026 Eric Brown
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from slowquant.aim.wfx_exporter import extract_wavefunction_payload

AIM_DIRECT_DEFAULT = False

_DIRECT_DIR = Path(__file__).resolve().parent / "direct"
_AMALGAMATION_DIR = _DIRECT_DIR / "amalgamation"
_LIB_CANDIDATES = (
    _DIRECT_DIR / "libslowquant_aim_direct.so",
    _DIRECT_DIR / "build" / "libslowquant_aim_direct.so",
)


class AimAtomResult(ctypes.Structure):
    """C17 ``aim_atom_result`` mirror structure."""

    _fields_ = [
        ("atom_index", ctypes.c_int32),
        ("nuclear_charge", ctypes.c_double),
        ("center", ctypes.c_double * 3),
        ("N", ctypes.c_double),
        ("q", ctypes.c_double),
        ("dipole", ctypes.c_double * 3),
        ("volume", ctypes.c_double),
        ("G", ctypes.c_double),
        ("K", ctypes.c_double),
        ("L", ctypes.c_double),
        ("E_virial", ctypes.c_double),
        ("V_IQA", ctypes.c_double),
        ("E_IQA", ctypes.c_double),
        ("dV_surf", ctypes.c_double),
        ("lambda_loc", ctypes.c_double),
    ]


class AimCPSearchReport(ctypes.Structure):
    """C17 ``aim_cp_search_report`` mirror structure."""

    _fields_ = [
        ("status_flags", ctypes.c_int32),
        ("n_found", ctypes.c_int32),
        ("n_written", ctypes.c_int32),
        ("counts_nbrc", ctypes.c_int32 * 4),
        ("euler", ctypes.c_int32),
        ("n_degenerate", ctypes.c_int32),
        ("n_local_test_failed", ctypes.c_int32),
        ("rounds", ctypes.c_int32),
        ("n_new_last_round", ctypes.c_int32),
        ("source_status", ctypes.c_int32),
        ("n_seeds", ctypes.c_int64),
        ("n_unconverged", ctypes.c_int64),
        ("n_left_region", ctypes.c_int64),
        ("n_below_floor", ctypes.c_int64),
        ("rho_floor", ctypes.c_double),
        ("box_lo", ctypes.c_double * 3),
        ("box_hi", ctypes.c_double * 3),
        ("box_face_rho_max", ctypes.c_double),
    ]


def is_aim_direct_enabled() -> bool:
    """Return True only when ``SLOWQUANT_AIM_DIRECT=1`` (OFF by default)."""
    return os.environ.get("SLOWQUANT_AIM_DIRECT", "0").strip().lower() in ("1", "true", "yes", "on")


def find_direct_libaim_path() -> Path | None:
    """Locate compiled ``libslowquant_aim_direct.so`` if present."""
    override = os.environ.get("SLOWQUANT_AIM_DIRECT_LIB", "").strip()
    if override:
        p = Path(override)
        return p if p.is_file() else None
    for cand in _LIB_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def has_direct_libaim() -> bool:
    """Return True when ``AIM_DIRECT`` is explicitly enabled and its shared library exists."""
    return is_aim_direct_enabled() and find_direct_libaim_path() is not None


def build_aim_direct(output_path: str | os.PathLike[str] | None = None) -> Path:
    """Compile the optional C17 ``libaim 0.0.1`` shared bridge offline."""
    out_p = Path(output_path) if output_path is not None else _LIB_CANDIDATES[0]
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "gcc",
        "-std=c17",
        "-O2",
        "-ffp-contract=off",
        "-shared",
        "-fPIC",
        f"-I{_AMALGAMATION_DIR}",
        str(_AMALGAMATION_DIR / "aim.c"),
        str(_DIRECT_DIR / "slowquant_aim_bridge.c"),
        "-lm",
        "-lpthread",
        "-o",
        str(out_p),
    ]
    subprocess.run(cmd, check=True)
    return out_p


def run_aim_direct(
    obj: Any,
    *,
    state: int | None = None,
    threads: int = 0,
    compute_iqa: bool = True,
) -> dict[str, Any]:
    """Execute in-memory ``libaim 0.0.1`` analysis when ``AIM_DIRECT`` is enabled."""
    if not is_aim_direct_enabled():
        raise RuntimeError("AIM_DIRECT is OFF by default; set SLOWQUANT_AIM_DIRECT=1 to enable.")
    lib_path = find_direct_libaim_path()
    if lib_path is None:
        raise FileNotFoundError(
            "libslowquant_aim_direct.so not found; compile via CMake -DAIM_DIRECT=ON or build_aim_direct()."
        )

    lib = ctypes.CDLL(str(lib_path))
    lib.sq_aim_run_raw_prims.restype = ctypes.c_int32
    lib.sq_aim_run_raw_prims.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        ctypes.c_int32,
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        ctypes.c_int32,
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(AimAtomResult),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        ctypes.POINTER(AimCPSearchReport),
    ]

    payload = extract_wavefunction_payload(obj, state=state)
    gmeta = payload["geometry"]
    n_at = int(gmeta["n_atoms"])
    z_arr = np.ascontiguousarray(gmeta["nuclear_charges"], dtype=np.float64)
    xyz = np.ascontiguousarray(gmeta["nuclear_coords"], dtype=np.float64)
    p_ctr0 = np.ascontiguousarray(np.asarray(payload["prim_centers"], dtype=np.int32) - 1)
    p_typ = np.ascontiguousarray(payload["prim_types"], dtype=np.int32)
    p_exp = np.ascontiguousarray(payload["prim_exponents"], dtype=np.float64)
    core_occ = np.ascontiguousarray(payload["core_occ"], dtype=np.float64)
    core_c = np.ascontiguousarray(payload["core_prim"].T, dtype=np.float64)

    ext_c = (
        np.ascontiguousarray(payload["ext_mo_prim"].T, dtype=np.float64)
        if payload["ext_mo_prim"] is not None
        else None
    )
    rdm1_ext = (
        np.ascontiguousarray(payload["state_rdms"][0]["rdm"], dtype=np.float64)
        if payload["state_rdms"]
        else None
    )
    a2 = payload["active_2rdms"]
    if a2 and a2.get("states"):
        act_idx0 = np.ascontiguousarray(np.asarray(a2["act_idx"], dtype=np.int32) - 1)
        n_act = int(act_idx0.size)
        n_inact = int(act_idx0[0]) if n_act > 0 else 0
        rdm1_act = np.ascontiguousarray(rdm1_ext[np.ix_(act_idx0, act_idx0)], dtype=np.float64)
        rdm2_act = np.ascontiguousarray(a2["states"][0]["rdm2"], dtype=np.float64)
    else:
        act_idx0 = None
        n_act = 0
        n_inact = 0
        rdm1_act = None
        rdm2_act = None

    n_mo_ext = int(ext_c.shape[0]) if ext_c is not None else 0
    if ext_c is not None:
        core_occ_call = np.zeros(n_mo_ext, dtype=np.float64)
    else:
        core_occ_call = core_occ

    atoms_out = (AimAtomResult * n_at)()
    delta_pair = np.zeros((n_at, n_at), dtype=np.float64)
    summary = np.zeros(8, dtype=np.float64)
    cp_rep = AimCPSearchReport()

    rc = lib.sq_aim_run_raw_prims(
        int(threads),
        n_at,
        z_arr,
        xyz,
        int(p_exp.size),
        p_ctr0,
        p_typ,
        p_exp,
        int(core_c.shape[0]),
        core_occ_call,
        core_c,
        n_mo_ext,
        ext_c.ctypes.data if ext_c is not None else 0,
        rdm1_ext.ctypes.data if rdm1_ext is not None else 0,
        n_inact,
        n_act,
        act_idx0.ctypes.data if act_idx0 is not None else 0,
        rdm1_act.ctypes.data if rdm1_act is not None else 0,
        rdm2_act.ctypes.data if rdm2_act is not None else 0,
        1 if compute_iqa else 0,
        atoms_out,
        delta_pair,
        summary,
        ctypes.byref(cp_rep),
    )

    return {
        "status": int(rc),
        "n_atoms": n_at,
        "euler": int(cp_rep.euler),
        "counts_nbrc": tuple(int(x) for x in cp_rep.counts_nbrc),
        "atoms": [
            {
                "atom_index": int(a.atom_index),
                "N": float(a.N),
                "q": float(a.q),
                "G": float(a.G),
                "K": float(a.K),
                "L": float(a.L),
                "V_IQA": float(a.V_IQA),
                "E_IQA": float(a.E_IQA),
            }
            for a in atoms_out
        ],
    }
