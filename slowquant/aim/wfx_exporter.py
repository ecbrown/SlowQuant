from __future__ import annotations

import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

from slowquant.molecule.constants import atom_to_properties
from slowquant.molecule.moleculeclass import _Molecule
from slowquant.unitary_coupled_cluster.operators import Epq, epqrs

AIM_WFX_VERSION = "AIM-WFX-3.0"
PGA_WFX_VERSION = "PGA-WFX-2.0"
PGA_WFX_GENERATOR = "SLOWQUANT"
AIM_C_AU = 137.035999084

# Canonical Keith <Primitive Types> 1..84 (s..i) -> (lx, ly, lz) Cartesian exponents
AIMALL_TYPE_POWERS: dict[int, tuple[int, int, int]] = {
    # s (1)
    1: (0, 0, 0),
    # p (2..4)
    2: (1, 0, 0),
    3: (0, 1, 0),
    4: (0, 0, 1),
    # d (5..10, axis-first)
    5: (2, 0, 0),
    6: (0, 2, 0),
    7: (0, 0, 2),
    8: (1, 1, 0),
    9: (1, 0, 1),
    10: (0, 1, 1),
    # f (11..20, axis-first)
    11: (3, 0, 0),
    12: (0, 3, 0),
    13: (0, 0, 3),
    14: (2, 1, 0),
    15: (2, 0, 1),
    16: (0, 2, 1),
    17: (1, 2, 0),
    18: (1, 0, 2),
    19: (0, 1, 2),
    20: (1, 1, 1),
    # g (21..35, axis-first)
    21: (4, 0, 0),
    22: (0, 4, 0),
    23: (0, 0, 4),
    24: (3, 1, 0),
    25: (3, 0, 1),
    26: (1, 3, 0),
    27: (0, 3, 1),
    28: (1, 0, 3),
    29: (0, 1, 3),
    30: (2, 2, 0),
    31: (2, 0, 2),
    32: (0, 2, 2),
    33: (2, 1, 1),
    34: (1, 2, 1),
    35: (1, 1, 2),
    # h (36..56, Keith reverse-lexicographic)
    36: (0, 0, 5),
    37: (0, 1, 4),
    38: (0, 2, 3),
    39: (0, 3, 2),
    40: (0, 4, 1),
    41: (0, 5, 0),
    42: (1, 0, 4),
    43: (1, 1, 3),
    44: (1, 2, 2),
    45: (1, 3, 1),
    46: (1, 4, 0),
    47: (2, 0, 3),
    48: (2, 1, 2),
    49: (2, 2, 1),
    50: (2, 3, 0),
    51: (3, 0, 2),
    52: (3, 1, 1),
    53: (3, 2, 0),
    54: (4, 0, 1),
    55: (4, 1, 0),
    56: (5, 0, 0),
    # i (57..84, Keith reverse-lexicographic)
    57: (0, 0, 6),
    58: (0, 1, 5),
    59: (0, 2, 4),
    60: (0, 3, 3),
    61: (0, 4, 2),
    62: (0, 5, 1),
    63: (0, 6, 0),
    64: (1, 0, 5),
    65: (1, 1, 4),
    66: (1, 2, 3),
    67: (1, 3, 2),
    68: (1, 4, 1),
    69: (1, 5, 0),
    70: (2, 0, 4),
    71: (2, 1, 3),
    72: (2, 2, 2),
    73: (2, 3, 1),
    74: (2, 4, 0),
    75: (3, 0, 3),
    76: (3, 1, 2),
    77: (3, 2, 1),
    78: (3, 3, 0),
    79: (4, 0, 2),
    80: (4, 1, 1),
    81: (4, 2, 0),
    82: (5, 0, 1),
    83: (5, 1, 0),
    84: (6, 0, 0),
}
POWERS_TO_AIMALL_TYPE: dict[tuple[int, int, int], int] = {v: k for k, v in AIMALL_TYPE_POWERS.items()}


def lxyz_to_keith_type(lx: int, ly: int, lz: int) -> int:
    """Map Cartesian exponents ``(lx, ly, lz)`` to canonical Keith primitive type ``1..84+``."""
    lx_i, ly_i, lz_i = int(lx), int(ly), int(lz)
    if lx_i < 0 or ly_i < 0 or lz_i < 0:
        raise ValueError(f"Negative Cartesian exponent in ({lx_i}, {ly_i}, {lz_i}).")
    key = (lx_i, ly_i, lz_i)
    if key in POWERS_TO_AIMALL_TYPE:
        return POWERS_TO_AIMALL_TYPE[key]
    ltot = lx_i + ly_i + lz_i
    return 1 + (ltot * (ltot + 1) * (ltot + 2)) // 6 + (lx_i * (2 * ltot + 3 - lx_i)) // 2 + ly_i


def keith_type_to_lxyz(ptype: int) -> tuple[int, int, int]:
    """Inverse mapping from Keith primitive type integer to ``(lx, ly, lz)``."""
    pt = int(ptype)
    if pt < 1:
        raise ValueError(f"Invalid Keith primitive type {pt} < 1.")
    if pt in AIMALL_TYPE_POWERS:
        return AIMALL_TYPE_POWERS[pt]
    ltot = 7
    while 1 + ((ltot + 1) * (ltot + 2) * (ltot + 3)) // 6 <= pt:
        ltot += 1
    rem = pt - (1 + (ltot * (ltot + 1) * (ltot + 2)) // 6)
    for lx in range(ltot + 1):
        row_len = ltot + 1 - lx
        if rem < row_len:
            return (lx, rem, ltot - lx - rem)
        rem -= row_len
    raise ValueError(f"Could not decode Keith primitive type {pt}.")


def _merge_raw_primitives(
    raw_centers: list[int],
    raw_types: list[int],
    raw_exps: list[float],
    raw_coeffs: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key_to_idx: dict[tuple[int, int, str], int] = {}
    uniq_centers: list[int] = []
    uniq_types: list[int] = []
    uniq_exps: list[float] = []
    uniq_coeffs: list[np.ndarray] = []
    for ctr_id, tcode, alpha, row in zip(raw_centers, raw_types, raw_exps, raw_coeffs):
        key = (ctr_id, tcode, f"{alpha:.14e}")
        idx = key_to_idx.get(key)
        if idx is None:
            key_to_idx[key] = len(uniq_coeffs)
            uniq_centers.append(ctr_id)
            uniq_types.append(tcode)
            uniq_exps.append(alpha)
            uniq_coeffs.append(row.copy())
        else:
            uniq_coeffs[idx] += row
    return (
        np.asarray(uniq_centers, dtype=np.int64),
        np.asarray(uniq_types, dtype=np.int64),
        np.asarray(uniq_exps, dtype=np.float64),
        np.vstack(uniq_coeffs),
    )


def unfold_slowquant_to_raw_primitives(
    mol: _Molecule,
    mo_coeff: np.ndarray,
    merge_duplicates: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unfold SlowQuant contracted Cartesian MOs onto unnormalized Cartesian primitives."""
    mo = np.asarray(mo_coeff, dtype=np.float64)
    nao, nmo = mo.shape
    if nao != mol.number_bf:
        raise ValueError(f"mo_coeff row count {nao} does not match mol.number_bf {mol.number_bf}.")

    atom_id_map = {id(atom): idx for idx, atom in enumerate(mol.atoms)}
    raw_centers: list[int] = []
    raw_types: list[int] = []
    raw_exps: list[float] = []
    raw_coeffs: list[np.ndarray] = []

    for shell in mol.shells:
        ia = atom_id_map.get(id(shell.origin_atom))
        if ia is None:
            dists = [float(np.linalg.norm(shell.center - a.coordinate)) for a in mol.atoms]
            ia = int(np.argmin(dists))
        for bf_i, ang in enumerate(shell.angular_moments):
            mu = int(shell.bf_idx[bf_i])
            tcode = lxyz_to_keith_type(int(ang[0]), int(ang[1]), int(ang[2]))
            for prim_i, alpha in enumerate(shell.exponents):
                weight = float(shell.normalization[bf_i, prim_i]) * float(shell.contraction_coefficients[prim_i])
                raw_centers.append(ia + 1)
                raw_types.append(tcode)
                raw_exps.append(float(alpha))
                raw_coeffs.append(weight * mo[mu, :])

    if not merge_duplicates:
        return (
            np.asarray(raw_centers, dtype=np.int64),
            np.asarray(raw_types, dtype=np.int64),
            np.asarray(raw_exps, dtype=np.float64),
            np.vstack(raw_coeffs),
        )
    return _merge_raw_primitives(raw_centers, raw_types, raw_exps, raw_coeffs)


def _unfold_pyscf_to_raw_primitives(
    mol: Any,
    mo_coeff: np.ndarray,
    merge_duplicates: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from pyscf import gto

    mo = np.asarray(mo_coeff, dtype=np.float64)
    nao, nmo = mo.shape
    sqrt_1_4pi = 0.282094791773878143
    sqrt_3_4pi = 0.488602511902919921

    raw_centers: list[int] = []
    raw_types: list[int] = []
    raw_exps: list[float] = []
    raw_coeffs: list[np.ndarray] = []

    p0 = 0
    for ib in range(mol.nbas):
        ia = int(mol.bas_atom(ib))
        l_ang = int(mol.bas_angular(ib))
        exps = np.asarray(mol.bas_exp(ib), dtype=np.float64)
        c_lib = np.asarray(mol._libcint_ctr_coeff(ib), dtype=np.float64)
        nprim, nctr = c_lib.shape
        ncart = (l_ang + 1) * (l_ang + 2) // 2

        if mol.cart:
            nang = ncart
            if l_ang == 0:
                ang_mat = np.eye(ncart) * sqrt_1_4pi
            elif l_ang == 1:
                ang_mat = np.eye(ncart) * sqrt_3_4pi
            else:
                ang_mat = np.eye(ncart)
        else:
            nang = 2 * l_ang + 1
            ang_mat = gto.cart2sph(l_ang, normalized=None)

        nd = nctr * nang
        mosub = mo[p0 : p0 + nd, :].reshape(nctr, nang, nmo)
        prim_block = np.einsum("pk,cy,kyi->cpi", c_lib, ang_mat, mosub)
        cart_powers = [
            (lx, ly, l_ang - lx - ly)
            for lx in range(l_ang, -1, -1)
            for ly in range(l_ang - lx, -1, -1)
        ]
        for ic, pwr in enumerate(cart_powers):
            tcode = lxyz_to_keith_type(*pwr)
            for ip in range(nprim):
                raw_centers.append(ia + 1)
                raw_types.append(tcode)
                raw_exps.append(float(exps[ip]))
                raw_coeffs.append(prim_block[ic, ip, :])
        p0 += nd

    if not merge_duplicates:
        return (
            np.asarray(raw_centers, dtype=np.int64),
            np.asarray(raw_types, dtype=np.int64),
            np.asarray(raw_exps, dtype=np.float64),
            np.vstack(raw_coeffs),
        )
    return _merge_raw_primitives(raw_centers, raw_types, raw_exps, raw_coeffs)


def _unfold_mol_mo(
    mol: Any,
    mo_coeff: np.ndarray,
    merge_duplicates: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(mol, _Molecule):
        return unfold_slowquant_to_raw_primitives(mol, mo_coeff, merge_duplicates=merge_duplicates)
    return _unfold_pyscf_to_raw_primitives(mol, mo_coeff, merge_duplicates=merge_duplicates)


def _double_factorial_even(k: int) -> float:
    if k <= 0:
        return 1.0
    val = 1.0
    for m in range(k - 1, 0, -2):
        val *= m
    return val


def _1d_raw_gaussian_overlap(l_arr: np.ndarray, a_arr: np.ndarray, alpha_arr: np.ndarray) -> np.ndarray:
    p = alpha_arr[:, None] + alpha_arr[None, :]
    p_ctr = (alpha_arr[:, None] * a_arr[:, None] + alpha_arr[None, :] * a_arr[None, :]) / p
    pa = p_ctr - a_arr[:, None]
    pb = p_ctr - a_arr[None, :]

    lmax = int(l_arr.max()) if l_arr.size > 0 else 0
    s1d = np.zeros_like(p)
    sqrt_pi_over_p = np.sqrt(np.pi / p)

    for l1 in range(lmax + 1):
        mask1 = l_arr == l1
        if not np.any(mask1):
            continue
        idx1 = np.where(mask1)[0]
        for l2 in range(lmax + 1):
            mask2 = l_arr == l2
            if not np.any(mask2):
                continue
            idx2 = np.where(mask2)[0]
            pa_sub = pa[np.ix_(idx1, idx2)]
            pb_sub = pb[np.ix_(idx1, idx2)]
            p_sub = p[np.ix_(idx1, idx2)]
            acc = np.zeros_like(p_sub)
            for i in range(l1 + 1):
                c1 = math.comb(l1, i) * (pa_sub ** (l1 - i))
                for j in range(l2 + 1):
                    if (i + j) % 2 != 0:
                        continue
                    df = _double_factorial_even(i + j)
                    c2 = math.comb(l2, j) * (pb_sub ** (l2 - j))
                    acc += c1 * c2 * (df / ((2.0 * p_sub) ** ((i + j) // 2)))
            s1d[np.ix_(idx1, idx2)] = acc * sqrt_pi_over_p[np.ix_(idx1, idx2)]
    return s1d


def compute_raw_primitive_overlap(
    nuclear_coords: np.ndarray,
    prim_centers: np.ndarray,
    prim_types: np.ndarray,
    prim_exponents: np.ndarray,
    prim_lxyz: np.ndarray | None = None,
) -> np.ndarray:
    """Analytical overlap matrix ``S_raw[j, k] = <chi_j | chi_k>`` for unnormalized primitives."""
    coords = np.asarray(nuclear_coords, dtype=np.float64)
    centers0 = np.asarray(prim_centers, dtype=np.int64) - 1
    types = np.asarray(prim_types, dtype=np.int64)
    exps = np.asarray(prim_exponents, dtype=np.float64)
    if prim_lxyz is not None:
        powers = np.asarray(prim_lxyz, dtype=np.int64).reshape(-1, 3)
    else:
        powers = np.array([keith_type_to_lxyz(int(t)) for t in types], dtype=np.int64)

    r_ctr = coords[centers0]
    diff2 = np.sum((r_ctr[:, None, :] - r_ctr[None, :, :]) ** 2, axis=-1)
    p = exps[:, None] + exps[None, :]
    mu = (exps[:, None] * exps[None, :]) / p
    k_ab = np.exp(-mu * diff2)

    ix = _1d_raw_gaussian_overlap(powers[:, 0], r_ctr[:, 0], exps)
    iy = _1d_raw_gaussian_overlap(powers[:, 1], r_ctr[:, 1], exps)
    iz = _1d_raw_gaussian_overlap(powers[:, 2], r_ctr[:, 2], exps)
    return k_ab * ix * iy * iz


def verify_wfx_orthonormality(
    data_or_filename: str | os.PathLike[str] | dict[str, Any],
    atol: float = 1e-12,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Verify analytically that ``<phi_p | phi_q> == delta_{pq}`` to ``< atol``."""
    data = read_wfx(data_or_filename) if isinstance(data_or_filename, (str, os.PathLike)) else data_or_filename
    s_raw = compute_raw_primitive_overlap(
        data["nuclear_coords"],
        data["prim_centers"],
        data["prim_types"],
        data["prim_exponents"],
        prim_lxyz=data.get("prim_lxyz"),
    )
    result: dict[str, Any] = {"passed": True, "max_abs_err_ext": 0.0, "max_abs_err_core": 0.0}

    if data.get("ext_mo_prim_coeff") is not None:
        c_ext = np.asarray(data["ext_mo_prim_coeff"], dtype=np.float64)
        s_ext = c_ext.T @ s_raw @ c_ext
        err_ext = float(np.max(np.abs(s_ext - np.eye(c_ext.shape[1]))))
        result["max_abs_err_ext"] = err_ext
        if err_ext >= atol:
            result["passed"] = False

    if data.get("mo_prim_coeff") is not None:
        c_core = np.asarray(data["mo_prim_coeff"], dtype=np.float64)
        spin_types = data.get("mo_spin_types", [])
        if all(st == "Alpha and Beta" for st in spin_types) or len(set(spin_types)) <= 1:
            s_core = c_core.T @ s_raw @ c_core
            err_core = float(np.max(np.abs(s_core - np.eye(c_core.shape[1]))))
        else:
            err_core = 0.0
            for target_spin in ("Alpha", "Beta"):
                idx = [i for i, st in enumerate(spin_types) if st == target_spin]
                if idx:
                    c_sp = c_core[:, idx]
                    s_sp = c_sp.T @ s_raw @ c_sp
                    err_core = max(err_core, float(np.max(np.abs(s_sp - np.eye(len(idx))))))
        result["max_abs_err_core"] = err_core
        if err_core >= atol:
            result["passed"] = False

    if raise_on_error and not result["passed"]:
        raise AssertionError(
            f"WFX MO orthonormality check failed (atol={atol}): "
            f"max_abs_err_ext={result['max_abs_err_ext']:.3e}, "
            f"max_abs_err_core={result['max_abs_err_core']:.3e}"
        )
    return result


def _mol_geometry_metadata(mol: Any) -> dict[str, Any]:
    if isinstance(mol, _Molecule):
        n_at = len(mol.atoms)
        names = [f"{a.atom_name}{i + 1}" for i, a in enumerate(mol.atoms)]
        at_nums = np.array([int(atom_to_properties(a.atom_name, "charge")) for a in mol.atoms], dtype=np.int64)
        charges = np.asarray(mol.atom_charges, dtype=np.float64)
        coords = np.asarray(mol.atom_coordinates, dtype=np.float64).reshape(n_at, 3)
        n_elec = int(mol.number_electrons)
        n_alpha = int(mol.number_electrons_alpha)
        n_beta = int(mol.number_electrons_beta)
        net_charge = int(mol.molecular_charge)
        vnn = float(mol.nuclear_repulsion)
        return {
            "n_atoms": n_at,
            "nuclear_names": names,
            "atomic_numbers": at_nums,
            "nuclear_charges": charges,
            "nuclear_coords": coords,
            "n_electrons": n_elec,
            "n_alpha": n_alpha,
            "n_beta": n_beta,
            "net_charge": net_charge,
            "vnn": vnn,
        }

    n_at = int(mol.natm)
    names = [f"{mol.atom_pure_symbol(ia)}{ia + 1}" for ia in range(n_at)]
    at_nums = np.array([int(round(mol.atom_charge(ia))) for ia in range(n_at)], dtype=np.int64)
    charges = np.asarray(mol.atom_charges(), dtype=np.float64)
    coords = np.asarray(mol.atom_coords(), dtype=np.float64).reshape(n_at, 3)
    neleca, nelecb = mol.nelec
    return {
        "n_atoms": n_at,
        "nuclear_names": names,
        "atomic_numbers": at_nums,
        "nuclear_charges": charges,
        "nuclear_coords": coords,
        "n_electrons": int(neleca + nelecb),
        "n_alpha": int(neleca),
        "n_beta": int(nelecb),
        "net_charge": int(mol.charge),
        "vnn": float(mol.energy_nuc()),
    }


def _compute_virial(energy_tot: float, kin_ao: np.ndarray | None, dm_ao: np.ndarray | None) -> float:
    if energy_tot != 0.0 and kin_ao is not None and dm_ao is not None:
        t_kin = float(np.einsum("pq,qp->", kin_ao, dm_ao))
        if abs(t_kin) > 1e-14:
            return -(float(energy_tot) - t_kin) / t_kin
    return 2.0


def _resolve_sa_ups_state_rdm12(wf: Any, state: int | None) -> tuple[np.ndarray, np.ndarray, float, list[dict[str, Any]]]:
    vnn = float(wf.int_gen.nuclear_nuclear_repulsion)
    e_states_elec = np.asarray(wf.energy_states, dtype=np.float64)
    n_st = int(wf.num_states)
    w = np.full(n_st, 1.0 / n_st, dtype=np.float64)
    state_ens = [
        {
            "state_idx": r + 1,
            "mult": 1,
            "irrep_id": 1,
            "weight": float(w[r]),
            "energy": float(e_states_elec[r] + vnn),
            "label": f"Root_{r + 1}",
        }
        for r in range(n_st)
    ]
    if state is None:
        return np.asarray(wf.rdm1, dtype=np.float64), np.asarray(wf.rdm2, dtype=np.float64), float(wf.sa_energy + vnn), state_ens

    r_idx = int(state)
    if not 0 <= r_idx < n_st:
        raise IndexError(f"state={r_idx} out of range [0, {n_st}).")
    from slowquant.unitary_coupled_cluster.operator_state_algebra import expectation_value

    if getattr(wf, "_state_ci_coeffs", None) is None:
        wf._do_state_ci()
    c_vec = np.zeros_like(wf.ci_coeffs[0])
    for k, coeff_k in enumerate(wf.ci_coeffs):
        c_vec += float(wf._state_ci_coeffs[k, r_idx]) * coeff_k

    n_act = int(wf.num_active_orbs)
    d1 = np.zeros((n_act, n_act), dtype=np.float64)
    for p in range(n_act):
        for q in range(p + 1):
            val = expectation_value(c_vec, [Epq(p, q)], c_vec, wf.ci_info, do_folding=False)
            d1[p, q] = val
            d1[q, p] = val

    d2 = np.zeros((n_act, n_act, n_act, n_act), dtype=np.float64)
    for p in range(n_act):
        for q in range(p + 1):
            for r in range(p + 1):
                if p == q:
                    s_lim = r + 1
                elif p == r:
                    s_lim = q + 1
                elif q < r:
                    s_lim = p
                else:
                    s_lim = p + 1
                for s in range(s_lim):
                    val = expectation_value(c_vec, [epqrs(p, q, r, s)], c_vec, wf.ci_info, do_folding=False)
                    d2[p, q, r, s] = val
                    d2[r, s, p, q] = val
                    d2[q, p, s, r] = val
                    d2[s, r, q, p] = val
    return d1, d2, float(e_states_elec[r_idx] + vnn), state_ens


def extract_wavefunction_payload(
    obj: Any,
    *,
    state: int | None = None,
    title: str | None = None,
    ext_fields: dict[str, Any] | None = None,
    occ_tol: float = 1e-14,
) -> dict[str, Any]:
    """Extract normalized AIM wavefunction, RDM, and AO-integral metadata from a SlowQuant object."""
    from slowquant.hartreefock.hartreefockclass import _HartreeFock
    from slowquant.SlowQuant import SlowQuant

    if isinstance(obj, SlowQuant):
        if not hasattr(obj, "hartree_fock"):
            raise ValueError("SlowQuant object has no initialized hartree_fock solver.")
        obj = obj.hartree_fock

    # 1. Hartree-Fock (RHF / UHF)
    if isinstance(obj, _HartreeFock):
        mol = obj.mol_obj
        int_obj = obj.int_obj
        gmeta = _mol_geometry_metadata(mol)
        kin_ao = int_obj.kinetic_energy_matrix
        last_kind = getattr(obj, "_last_scf_kind", None)
        has_rhf = hasattr(obj, "mo_coeff") and hasattr(obj, "E_hf")
        has_uhf = hasattr(obj, "mo_coeff_alpha") and hasattr(obj, "mo_coeff_beta") and hasattr(obj, "E_uhf")
        is_uhf = (last_kind == "uhf" and has_uhf) or (has_uhf and not has_rhf)

        if is_uhf:
            mo_a = np.asarray(obj.mo_coeff_alpha, dtype=np.float64)
            mo_b = np.asarray(obj.mo_coeff_beta, dtype=np.float64)
            n_a, n_b = gmeta["n_alpha"], gmeta["n_beta"]
            occ_a = np.zeros(mo_a.shape[1], dtype=np.float64)
            occ_b = np.zeros(mo_b.shape[1], dtype=np.float64)
            occ_a[:n_a] = 1.0
            occ_b[:n_b] = 1.0
            ene_a = np.diag(mo_a.T @ obj.fock_matrix_alpha @ mo_a) if hasattr(obj, "fock_matrix_alpha") else np.zeros(mo_a.shape[1])
            ene_b = np.diag(mo_b.T @ obj.fock_matrix_beta @ mo_b) if hasattr(obj, "fock_matrix_beta") else np.zeros(mo_b.shape[1])
            ia = np.where(np.abs(occ_a) > occ_tol)[0]
            ib = np.where(np.abs(occ_b) > occ_tol)[0]

            prim_c, prim_t, prim_e, prim_a = _unfold_mol_mo(mol, mo_a)
            _, _, _, prim_b = _unfold_mol_mo(mol, mo_b)
            core_prim = np.hstack([prim_a[:, ia], prim_b[:, ib]])
            core_occ = np.concatenate([occ_a[ia], occ_b[ib]])
            core_ene = np.concatenate([ene_a[ia], ene_b[ib]])
            core_spins = ["Alpha"] * len(ia) + ["Beta"] * len(ib)
            dm_ao = mo_a[:, ia] @ mo_a[:, ia].T + mo_b[:, ib] @ mo_b[:, ib].T
            e_tot = float(obj.E_uhf) + gmeta["vnn"]
            model_str = "UHF"
            mult = abs(n_a - n_b) + 1
            fock_mat = None
            ext_mo_prim = None
        else:
            mo_c = np.asarray(obj.mo_coeff, dtype=np.float64)
            n_a, n_b = gmeta["n_alpha"], gmeta["n_beta"]
            n_doub = min(n_a, n_b)
            n_sing = abs(n_a - n_b)
            occ = np.zeros(mo_c.shape[1], dtype=np.float64)
            occ[:n_doub] = 2.0
            occ[n_doub : n_doub + n_sing] = 1.0
            ene = np.diag(mo_c.T @ obj.fock_matrix @ mo_c) if hasattr(obj, "fock_matrix") else np.zeros(mo_c.shape[1])
            idx = np.where(np.abs(occ) > occ_tol)[0]
            prim_c, prim_t, prim_e, all_prim = _unfold_mol_mo(mol, mo_c)
            core_prim = all_prim[:, idx]
            core_occ = occ[idx]
            core_ene = ene[idx]
            core_spins = ["Alpha and Beta"] * len(idx)
            dm_ao = (mo_c[:, idx] * core_occ) @ mo_c[:, idx].T
            e_tot = float(obj.E_hf) + gmeta["vnn"]
            model_str = "ROHF" if n_sing > 0 else "RHF"
            mult = n_sing + 1
            fock_mat = getattr(obj, "fock_matrix", None)
            ext_mo_prim = None

        return {
            "geometry": gmeta,
            "title": title or f"SlowQuant {model_str}",
            "keywords": "GTO",
            "model": model_str,
            "multiplicity": int(mult),
            "energy_tot": e_tot,
            "virial_ratio": _compute_virial(e_tot, kin_ao, dm_ao),
            "prim_centers": prim_c,
            "prim_types": prim_t,
            "prim_exponents": prim_e,
            "core_prim": core_prim,
            "core_occ": core_occ,
            "core_ene": core_ene,
            "core_spins": core_spins,
            "ext_mo_prim": ext_mo_prim,
            "state_ensemble": None,
            "state_rdms": None,
            "active_2rdms": None,
            "gas_subspaces": None,
            "ext_fields": ext_fields,
            "pair_density_unavailable": False,
            "mol_obj": mol,
            "int_obj": int_obj,
            "fock_matrix": fock_mat,
        }

    # 2. Correlated active-space WaveFunction (SA-GASSCF, SA-UPS, UCC, UPS)
    if not (hasattr(obj, "c_mo") and hasattr(obj, "int_gen")):
        raise TypeError(f"Unsupported SlowQuant object for AIM export: {type(obj)!r}")

    int_source = obj.int_gen.int_obj
    if hasattr(int_source, "molecule"):
        mol = int_source.molecule
        int_obj = int_source.integral
    else:
        mol = int_source
        int_obj = None

    gmeta = _mol_geometry_metadata(mol)
    kin_ao = np.asarray(obj.int_gen.kinetic_energy, dtype=np.float64)
    mo_coeff = np.asarray(obj.c_mo, dtype=np.float64)
    nmo = mo_coeff.shape[1]
    n_inact = int(obj.num_inactive_orbs)
    n_act = int(obj.num_active_orbs)

    gas_subspaces: list[tuple[int, int, int, str]] | None = None
    state_ensemble: list[dict[str, Any]] | None = None

    if hasattr(obj, "gas_spaces") and hasattr(obj, "state_rdm1"):
        # WaveFunctionSAGASSCF
        gas_subspaces = [(g.n_orbs, g.min_elec, g.max_elec, g.label) for g in obj.gas_spaces]
        state_ensemble = obj.state_ensemble
        mult = int(obj.multiplicity)
        if state is None:
            rdm1_act = np.asarray(obj.rdm1, dtype=np.float64)
            rdm2_act = np.asarray(obj.rdm2, dtype=np.float64)
            e_tot = float(obj.sa_total_energy)
            state_lbl = "SA"
        else:
            r_idx = int(state)
            rdm1_act = np.asarray(obj.state_rdm1(r_idx), dtype=np.float64)
            rdm2_act = np.asarray(obj.state_rdm2(r_idx), dtype=np.float64)
            e_tot = float(obj.total_energies[r_idx])
            state_lbl = f"root{r_idx}"
        model_str = f"SA-GASSCF({obj.n_gas}GAS,{obj.num_active_elec}e,{n_act}o,{state_lbl})"
    elif hasattr(obj, "num_states") and hasattr(obj, "sa_energy"):
        # WaveFunctionSAUPS
        mult = 1
        rdm1_act, rdm2_act, e_tot, state_ensemble = _resolve_sa_ups_state_rdm12(obj, state)
        model_str = f"SA-UPS({obj.num_active_elec}e,{n_act}o)"
    else:
        # WaveFunctionUCC / WaveFunctionUPS
        mult = 1
        rdm1_act = np.asarray(obj.rdm1, dtype=np.float64)
        rdm2_act = np.asarray(obj.rdm2, dtype=np.float64)
        e_tot = float(obj.energy_elec) + gmeta["vnn"]
        model_str = f"{type(obj).__name__}({obj.num_active_elec}e,{n_act}o)"

    d_mo = np.zeros((nmo, nmo), dtype=np.float64)
    if n_inact > 0:
        d_mo[:n_inact, :n_inact] = 2.0 * np.eye(n_inact, dtype=np.float64)
    if n_act > 0:
        d_mo[n_inact : n_inact + n_act, n_inact : n_inact + n_act] = rdm1_act
    d_mo = 0.5 * (d_mo + d_mo.T)

    nat_occ, nat_u = np.linalg.eigh(d_mo)
    order = np.argsort(-nat_occ)
    nat_occ = np.maximum(nat_occ[order], 0.0)
    nat_mo = mo_coeff @ nat_u[:, order]
    occ_idx = np.where(nat_occ > occ_tol)[0]
    if occ_idx.size == 0:
        occ_idx = np.arange(nmo)

    prim_c, prim_t, prim_e, ext_mo_prim = _unfold_mol_mo(mol, mo_coeff)
    _, _, _, nat_prim = _unfold_mol_mo(mol, nat_mo[:, occ_idx])

    dm_ao = mo_coeff @ d_mo @ mo_coeff.T
    active_2rdms = (
        {
            "act_idx": list(range(n_inact + 1, n_inact + n_act + 1)),
            "states": [{"state_idx": 1, "rdm2": rdm2_act}],
        }
        if n_act > 0
        else None
    )

    return {
        "geometry": gmeta,
        "title": title or f"SlowQuant {model_str}",
        "keywords": "GTO",
        "model": model_str,
        "multiplicity": int(mult),
        "energy_tot": e_tot,
        "virial_ratio": _compute_virial(e_tot, kin_ao, dm_ao),
        "prim_centers": prim_c,
        "prim_types": prim_t,
        "prim_exponents": prim_e,
        "core_prim": nat_prim,
        "core_occ": nat_occ[occ_idx],
        "core_ene": np.zeros(len(occ_idx), dtype=np.float64),
        "core_spins": ["Alpha and Beta"] * len(occ_idx),
        "ext_mo_prim": ext_mo_prim,
        "state_ensemble": state_ensemble,
        "state_rdms": [{"state_idx": 1, "kind": "CI_UNRELAXED", "rdm": d_mo}],
        "active_2rdms": active_2rdms,
        "gas_subspaces": gas_subspaces,
        "ext_fields": ext_fields,
        "pair_density_unavailable": False,
        "mol_obj": mol,
        "int_obj": int_obj,
        "fock_matrix": None,
    }


def _write_int_block(fout: Any, tag: str, values: Any, per_line: int = 5) -> None:
    fout.write(f"<{tag}>\n")
    vals = [int(v) for v in values]
    for i0 in range(0, len(vals), per_line):
        chunk = vals[i0 : i0 + per_line]
        fout.write(" " + " ".join(f"{v:6d}" for v in chunk) + "\n")
    fout.write(f"</{tag}>\n\n")


def _write_float_block(fout: Any, tag: str, values: Any, per_line: int = 5, fmt: str = "%24.16E") -> None:
    fout.write(f"<{tag}>\n")
    vals = np.asarray(values, dtype=np.float64).ravel()
    for i0 in range(0, vals.size, per_line):
        chunk = vals[i0 : i0 + per_line]
        fout.write(" " + " ".join(fmt % float(v) for v in chunk) + "\n")
    fout.write(f"</{tag}>\n\n")


def _write_matrix_lines(fout: Any, mat: Any, per_line: int = 5, fmt: str = "%24.16E") -> None:
    vals = np.asarray(mat, dtype=np.float64).ravel(order="C")
    for i0 in range(0, vals.size, per_line):
        chunk = vals[i0 : i0 + per_line]
        fout.write(" " + " ".join(fmt % float(v) for v in chunk) + "\n")


def write_wfx(
    filename: str | os.PathLike[str],
    obj: Any,
    *,
    state: int | None = None,
    title: str | None = None,
    ext_fields: dict[str, Any] | None = None,
    occ_tol: float = 1e-14,
) -> str:
    """Export a SlowQuant SCF or correlated wavefunction object to ``AIM-WFX-3.0`` / ``PGA-WFX-2.0``."""
    out_p = Path(filename)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = extract_wavefunction_payload(obj, state=state, title=title, ext_fields=ext_fields, occ_tol=occ_tol)

    gmeta = payload["geometry"]
    n_atoms = int(gmeta["n_atoms"])
    n_prims = int(payload["prim_exponents"].size)
    n_occ_mo = int(payload["core_prim"].shape[1])

    e_vec = np.zeros(3, dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    efg_vec = np.zeros(6, dtype=np.float64)
    if ext_fields is not None:
        if ext_fields.get("E") is not None:
            e_vec[:] = np.asarray(ext_fields["E"], dtype=np.float64)
        if ext_fields.get("B") is not None:
            b_vec[:] = np.asarray(ext_fields["B"], dtype=np.float64)
        if ext_fields.get("EFG") is not None:
            efg_vec[:] = np.asarray(ext_fields["EFG"], dtype=np.float64)
    n_pert = 3 if (np.linalg.norm(e_vec) > 0.0 or np.linalg.norm(b_vec) > 0.0) else 0

    tmp_p = out_p.with_name(f"{out_p.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_p, "w", encoding="utf-8") as fout:
            fout.write("<Title>\n")
            fout.write(f" {payload['title']}\n")
            fout.write("</Title>\n\n")

            fout.write("<Keywords>\n")
            fout.write(f" {payload['keywords']}\n")
            fout.write("</Keywords>\n\n")

            fout.write("<Number of Nuclei>\n")
            fout.write(f" {n_atoms}\n")
            fout.write("</Number of Nuclei>\n\n")

            fout.write("<Number of Primitives>\n")
            fout.write(f" {n_prims}\n")
            fout.write("</Number of Primitives>\n\n")

            fout.write("<Number of Occupied Molecular Orbitals>\n")
            fout.write(f" {n_occ_mo}\n")
            fout.write("</Number of Occupied Molecular Orbitals>\n\n")

            fout.write("<Number of Perturbations>\n")
            fout.write(f" {n_pert}\n")
            fout.write("</Number of Perturbations>\n\n")

            fout.write("<Net Charge>\n")
            fout.write(f" {gmeta['net_charge']}\n")
            fout.write("</Net Charge>\n\n")

            fout.write("<Number of Electrons>\n")
            fout.write(f" {gmeta['n_electrons']}\n")
            fout.write("</Number of Electrons>\n\n")

            fout.write("<Number of Alpha Electrons>\n")
            fout.write(f" {gmeta['n_alpha']}\n")
            fout.write("</Number of Alpha Electrons>\n\n")

            fout.write("<Number of Beta Electrons>\n")
            fout.write(f" {gmeta['n_beta']}\n")
            fout.write("</Number of Beta Electrons>\n\n")

            fout.write("<Electronic Spin Multiplicity>\n")
            fout.write(f" {payload['multiplicity']}\n")
            fout.write("</Electronic Spin Multiplicity>\n\n")

            fout.write("<Model>\n")
            fout.write(f" {payload['model']}\n")
            fout.write("</Model>\n\n")

            fout.write("<Nuclear Names>\n")
            for nm in gmeta["nuclear_names"]:
                fout.write(f" {nm}\n")
            fout.write("</Nuclear Names>\n\n")

            _write_int_block(fout, "Atomic Numbers", gmeta["atomic_numbers"], per_line=5)
            _write_float_block(fout, "Nuclear Charges", gmeta["nuclear_charges"], per_line=5)

            fout.write("<Nuclear Cartesian Coordinates>\n")
            for row in gmeta["nuclear_coords"]:
                fout.write(" %24.16E %24.16E %24.16E\n" % (float(row[0]), float(row[1]), float(row[2])))
            fout.write("</Nuclear Cartesian Coordinates>\n\n")

            _write_int_block(fout, "Primitive Centers", payload["prim_centers"], per_line=5)
            _write_int_block(fout, "Primitive Types", payload["prim_types"], per_line=5)
            _write_float_block(fout, "Primitive Exponents", payload["prim_exponents"], per_line=5)

            _write_float_block(fout, "Molecular Orbital Occupation Numbers", payload["core_occ"], per_line=5)
            _write_float_block(fout, "Molecular Orbital Energies", payload["core_ene"], per_line=5)

            fout.write("<Molecular Orbital Spin Types>\n")
            for st in payload["core_spins"]:
                fout.write(f" {st}\n")
            fout.write("</Molecular Orbital Spin Types>\n\n")

            fout.write("<Molecular Orbital Primitive Coefficients>\n")
            for imo in range(n_occ_mo):
                fout.write("<MO Number>\n")
                fout.write(f" {imo + 1}\n")
                fout.write("</MO Number>\n")
                _write_matrix_lines(fout, payload["core_prim"][:, imo], per_line=5)
            fout.write("</Molecular Orbital Primitive Coefficients>\n\n")

            fout.write("<Energy = T + Vne + Vee + Vnn>\n")
            fout.write(" %22.15E\n" % float(payload["energy_tot"]))
            fout.write("</Energy = T + Vne + Vee + Vnn>\n\n")

            fout.write("<Virial Ratio (-V/T)>\n")
            fout.write(" %22.15E\n" % float(payload["virial_ratio"]))
            fout.write("</Virial Ratio (-V/T)>\n\n")

            fout.write("<AIM Extended WFX Version>\n")
            fout.write(f" {AIM_WFX_VERSION}  {PGA_WFX_GENERATOR}\n")
            fout.write("</AIM Extended WFX Version>\n\n")

            fout.write("<PGA Extended WFX Version>\n")
            fout.write(f" {PGA_WFX_VERSION}  {PGA_WFX_GENERATOR}\n")
            fout.write("</PGA Extended WFX Version>\n\n")

            if payload["pair_density_unavailable"]:
                fout.write("<AIM Pair Density Unavailable>\n 1\n</AIM Pair Density Unavailable>\n\n")

            fout.write("<Primitive Exponents Lx Ly Lz>\n")
            for tcode in payload["prim_types"]:
                lx, ly, lz = keith_type_to_lxyz(int(tcode))
                fout.write(f" {lx:3d} {ly:3d} {lz:3d}\n")
            fout.write("</Primitive Exponents Lx Ly Lz>\n\n")

            if payload["ext_mo_prim"] is not None:
                ext_c = payload["ext_mo_prim"]
                nmo_ext = ext_c.shape[1]
                fout.write("<Extended MO Count>\n")
                fout.write(f" {nmo_ext}\n")
                fout.write("</Extended MO Count>\n\n")

                fout.write("<Extended MO Primitive Coefficients>\n")
                for p in range(nmo_ext):
                    fout.write("<MO Number>\n")
                    fout.write(f" {p + 1}\n")
                    fout.write("</MO Number>\n")
                    _write_matrix_lines(fout, ext_c[:, p], per_line=5)
                fout.write("</Extended MO Primitive Coefficients>\n\n")

            fout.write("<External Electromagnetic Fields>\n")
            fout.write(" %22.15E %22.15E %22.15E\n" % tuple(e_vec))
            fout.write(" %22.15E %22.15E %22.15E\n" % tuple(b_vec))
            fout.write(" %22.15E %22.15E %22.15E %22.15E %22.15E %22.15E\n" % tuple(efg_vec))
            fout.write("</External Electromagnetic Fields>\n\n")

            if payload["gas_subspaces"] is not None:
                fout.write("<GAS Subspace Specification>\n")
                fout.write(f" {len(payload['gas_subspaces'])}\n")
                for n_orbs, min_e, max_e, lbl in payload["gas_subspaces"]:
                    fout.write(f" {n_orbs} {min_e} {max_e} {lbl}\n")
                fout.write("</GAS Subspace Specification>\n\n")

            if payload["state_ensemble"] is not None:
                fout.write("<State Ensemble Metadata>\n")
                fout.write(f" {len(payload['state_ensemble'])}\n")
                for st in payload["state_ensemble"]:
                    fout.write(
                        " %4d  %3d  %3d  %22.15E  %22.15E  %s\n"
                        % (
                            int(st["state_idx"]),
                            int(st["mult"]),
                            int(st.get("irrep_id", 1)),
                            float(st["weight"]),
                            float(st["energy"]),
                            str(st["label"]),
                        )
                    )
                fout.write("</State Ensemble Metadata>\n\n")

            if payload["state_rdms"] is not None:
                fout.write("<State Specific 1-RDMs>\n")
                for blk in payload["state_rdms"]:
                    fout.write("<RDM Block>\n")
                    fout.write(f" {int(blk['state_idx'])}  {str(blk['kind'])}\n")
                    _write_matrix_lines(fout, blk["rdm"], per_line=5)
                    fout.write("</RDM Block>\n")
                fout.write("</State Specific 1-RDMs>\n\n")

            if payload["active_2rdms"] is not None:
                a2 = payload["active_2rdms"]
                act_idx = [int(i) for i in a2["act_idx"]]
                fout.write("<Active 2-RDMs>\n")
                fout.write(f" {len(act_idx)}\n")
                fout.write(" " + " ".join(str(i) for i in act_idx) + "\n")
                for st_blk in a2.get("states", []):
                    fout.write("<2RDM Block>\n")
                    fout.write(f" {int(st_blk['state_idx'])}\n")
                    _write_matrix_lines(fout, st_blk["rdm2"], per_line=5)
                    fout.write("</2RDM Block>\n")
                fout.write("</Active 2-RDMs>\n\n")

            fout.write("<End of WFX File>\n")
        os.replace(tmp_p, out_p)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink()
        raise
    return str(out_p)


_TOP_TAG_RE = re.compile(r"<(?!/)(?P<tag>[^>]+?)>(?P<body>.*?)</(?P=tag)>", re.DOTALL)


def _parse_floats(text: str) -> np.ndarray:
    return np.fromstring(text.replace("D", "E").replace("d", "e"), sep=" ", dtype=np.float64)


def _parse_ints(text: str) -> np.ndarray:
    return np.fromstring(text, sep=" ", dtype=np.int64)


def _parse_mo_prim_section(body: str, nprim: int) -> np.ndarray:
    parts = re.split(r"<MO Number>\s*\d+\s*</MO Number>", body)
    cols = []
    for chunk in parts[1:]:
        vals = _parse_floats(chunk)
        if vals.size != nprim:
            raise ValueError(f"Expected {nprim} primitive coefficients in MO block, got {vals.size}.")
        cols.append(vals)
    if not cols:
        return np.zeros((nprim, 0), dtype=np.float64)
    return np.column_stack(cols)


def read_wfx(filename: str | os.PathLike[str]) -> dict[str, Any]:
    """Read an ``AIM-WFX-3.0`` / ``PGA-WFX-2.0`` file into a structured dictionary."""
    content = Path(filename).read_text(encoding="utf-8")
    sections: dict[str, str] = {}
    nested_containers = [
        "Molecular Orbital Primitive Coefficients",
        "Extended MO Primitive Coefficients",
        "State Specific 1-RDMs",
        "Active 2-RDMs",
    ]
    for tag in nested_containers:
        m = re.search(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", content, re.DOTALL)
        if m:
            sections[tag] = m.group(1)

    masked = content
    for tag in nested_containers:
        masked = re.sub(rf"<{re.escape(tag)}>.*?</{re.escape(tag)}>", "", masked, flags=re.DOTALL)
    for m in _TOP_TAG_RE.finditer(masked):
        sections[m.group("tag")] = m.group("body")

    n_nuclei = int(_parse_ints(sections["Number of Nuclei"])[0])
    n_prims = int(_parse_ints(sections["Number of Primitives"])[0])
    n_occ_mo = int(_parse_ints(sections["Number of Occupied Molecular Orbitals"])[0])

    out: dict[str, Any] = {
        "title": sections.get("Title", "").strip(),
        "keywords": sections.get("Keywords", "").strip(),
        "model": sections.get("Model", "").strip(),
        "n_nuclei": n_nuclei,
        "n_primitives": n_prims,
        "n_occ_mo": n_occ_mo,
        "n_electrons": float(_parse_floats(sections["Number of Electrons"])[0]),
        "nuclear_charges": _parse_floats(sections["Nuclear Charges"]),
        "nuclear_coords": _parse_floats(sections["Nuclear Cartesian Coordinates"]).reshape(n_nuclei, 3),
        "prim_centers": _parse_ints(sections["Primitive Centers"]),
        "prim_types": _parse_ints(sections["Primitive Types"]),
        "prim_exponents": _parse_floats(sections["Primitive Exponents"]),
        "mo_occ": _parse_floats(sections["Molecular Orbital Occupation Numbers"]),
        "mo_spin_types": [ln.strip() for ln in sections.get("Molecular Orbital Spin Types", "").splitlines() if ln.strip()],
        "mo_prim_coeff": _parse_mo_prim_section(sections["Molecular Orbital Primitive Coefficients"], n_prims),
    }
    if "Primitive Exponents Lx Ly Lz" in sections:
        out["prim_lxyz"] = _parse_ints(sections["Primitive Exponents Lx Ly Lz"]).reshape(n_prims, 3)
    if "Extended MO Primitive Coefficients" in sections:
        out["ext_mo_count"] = int(_parse_ints(sections["Extended MO Count"])[0])
        out["ext_mo_prim_coeff"] = _parse_mo_prim_section(sections["Extended MO Primitive Coefficients"], n_prims)
    return out


_EXPORT_SEQ = 0


def maybe_export_aim_from_env(
    obj: Any,
    *,
    stem: str | None = None,
    state: int | None = None,
    title: str | None = None,
    ext_fields: dict[str, Any] | None = None,
) -> dict[str, str] | None:
    """Silently export WFX (and AIM HDF5 if available) when ``SLOWQUANT_AIM_EXPORT_DIR`` is set."""
    global _EXPORT_SEQ
    export_dir = os.environ.get("SLOWQUANT_AIM_EXPORT_DIR", "").strip()
    if not export_dir:
        return None

    _EXPORT_SEQ += 1
    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_stem = os.environ.get("SLOWQUANT_AIM_EXPORT_STEM", "").strip()
    base_stem = stem or env_stem or f"{_EXPORT_SEQ:03d}_{type(obj).__name__.lower()}"
    wfx_path = write_wfx(out_dir / f"{base_stem}.in.wfx", obj, state=state, title=title, ext_fields=ext_fields)
    exported: dict[str, str] = {"wfx": wfx_path}
    try:
        from slowquant.aim.h5_exporter import write_aimh5
    except ImportError:
        return exported
    exported["h5"] = write_aimh5(out_dir / f"{base_stem}.in.h5", obj, state=state, title=title, ext_fields=ext_fields)
    return exported
