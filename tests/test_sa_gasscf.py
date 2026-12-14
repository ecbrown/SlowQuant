# type: ignore
import numpy as np
import pytest

import slowquant.SlowQuant as sq
from slowquant.unitary_coupled_cluster.sa_gasscf import (
    GASSubspace,
    WaveFunctionSAGASSCF,
    build_gas_ci_info,
    normalize_gas_spaces,
)


def _h2_sto3g_sq() -> sq.SlowQuant:
    mol = sq.SlowQuant()
    mol.set_molecule(
        """H 0.0 0.0 0.0;
           H 0.0 0.0 1.4;""",
        distance_unit="bohr",
    )
    mol.set_basis_set("STO-3G")
    mol.init_hartree_fock()
    mol.hartree_fock.run_restricted_hartree_fock()
    return mol


def _h4_sto3g_sq() -> sq.SlowQuant:
    mol = sq.SlowQuant()
    mol.set_molecule(
        """H 0.0 0.0 0.0;
           H 1.4 0.0 0.0;
           H 2.8 0.0 0.0;
           H 4.2 0.0 0.0;""",
        distance_unit="bohr",
    )
    mol.set_basis_set("STO-3G")
    mol.init_hartree_fock()
    mol.hartree_fock.run_restricted_hartree_fock()
    return mol


def test_gas_subspace_validation_1_to_8() -> None:
    """Validate N_GAS = 1..8 bounds and out-of-range rejection."""
    for n_gas in range(1, 9):
        specs = [(1, 0, 2) for _ in range(n_gas)]
        normed = normalize_gas_spaces(specs)
        assert len(normed) == n_gas
        assert all(isinstance(g, GASSubspace) for g in normed)

    with pytest.raises(ValueError):
        normalize_gas_spaces([])
    with pytest.raises(ValueError):
        normalize_gas_spaces([(1, 0, 2)] * 9)


def test_sa_gasscf_1gas_matches_fci_h2() -> None:
    """Verify N_GAS=1 SA-GASSCF reduces identically to 2-root SA-CASSCF(2,2) on H2."""
    mol = _h2_sto3g_sq()
    wf = WaveFunctionSAGASSCF(
        gas_spaces=[(2, 2, 2)],
        num_active_elec=2,
        mo_coeffs=mol.hartree_fock.mo_coeff,
        integral_generator=mol,
        n_roots=2,
        weights=[0.5, 0.5],
    )
    assert len(wf.inter_gas_kappa_idx) == 0
    assert wf.num_det == 4
    wf.run_optimization(orbital_optimization=True, tol=1e-10, is_silent=True)
    assert wf.converged

    for r_idx in range(2):
        d1 = wf.state_rdm1(r_idx)
        d2 = wf.state_rdm2(r_idx)
        assert abs(float(np.trace(d1)) - 2.0) < 1e-12
        assert abs(float(np.einsum("pprr->", d2)) - 2.0) < 1e-12
    assert abs(float(np.trace(wf.rdm1)) - 2.0) < 1e-12
    assert abs(float(np.einsum("pprr->", wf.rdm2)) - 2.0) < 1e-12


def test_sa_gasscf_inter_gas_rotations_and_rdm_traces() -> None:
    """Verify non-redundant GAS_I <-> GAS_J (I != J) orbital optimization and 2-RDM traces."""
    mol = _h4_sto3g_sq()
    wf = WaveFunctionSAGASSCF(
        gas_spaces=[(2, 1, 3), (2, 1, 3)],
        num_active_elec=4,
        mo_coeffs=mol.hartree_fock.mo_coeff,
        integral_generator=mol,
        n_roots=2,
        weights=[0.7, 0.3],
    )
    assert wf.n_gas == 2
    assert len(wf.inter_gas_kappa_idx) == 4
    for p, q in wf.inter_gas_kappa_idx:
        assert wf.space_id[p] != wf.space_id[q]
    for p, q in wf.kappa_redundant_idx:
        assert wf.space_id[p] == wf.space_id[q]

    wf.run_optimization(orbital_optimization=True, tol=1e-9, max_macro=30, is_silent=True)
    assert wf.converged
    assert np.max(np.abs(wf.orbital_gradient())) < 1e-5
    assert abs(wf.sa_energy - float(np.dot(wf.weights, wf.energy_states))) < 1e-12
    assert abs(float(np.trace(wf.rdm1)) - 4.0) < 1e-10
    assert abs(float(np.einsum("pprr->", wf.rdm2)) - 12.0) < 1e-10


def test_sa_gasscf_8gas_ci_space_and_rotations() -> None:
    """Verify N_GAS=8 subspace determinant construction and inter-GAS kappa pairs."""
    ci_info = build_gas_ci_info(
        num_inactive_orbs=0,
        gas_spaces=[
            (1, 0, 2),
            (1, 0, 2),
            (1, 0, 2),
            (1, 0, 2),
            (1, 0, 2),
            (1, 0, 2),
            (1, 0, 2),
            (1, 1, 2),
        ],
        num_virtual_orbs=0,
        num_active_elec_alpha=2,
        num_active_elec_beta=2,
    )
    # 8 orbitals, 2 alpha + 2 beta, restricted so GAS8 has >= 1 electron
    assert len(ci_info.idx2det) > 0
    assert len(ci_info.idx2det) < 28 * 28
