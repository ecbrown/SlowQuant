# type: ignore
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

import slowquant.SlowQuant as sq
from slowquant.aim import AIMH5_CANONICAL_GROUPS, read_aimh5_summary, write_aimh5
from slowquant.unitary_coupled_cluster.sa_gasscf import WaveFunctionSAGASSCF


def test_aimh5_14_groups_v110_and_sagasscf(tmp_path: Path) -> None:
    """Verify canonical 14-group AIM HDF5 V110 schema on RHF and SA-GASSCF."""
    mol = sq.SlowQuant()
    mol.set_molecule("H 0.0 0.0 0.0; H 0.0 0.0 1.4;", distance_unit="bohr")
    mol.set_basis_set("cc-pVDZ")
    mol.init_hartree_fock()
    mol.hartree_fock.run_restricted_hartree_fock()

    h5_rhf = tmp_path / "h2_rhf.in.h5"
    write_aimh5(h5_rhf, mol.hartree_fock, title="H2 RHF/cc-pVDZ")
    summ = read_aimh5_summary(h5_rhf)
    assert summ["format"] == "aimh5"
    assert summ["format_version"] == "1.0.0"
    assert summ["hdf5_libver"] == "V110"
    assert summ["index_base"] == 0
    assert set(summ["groups"]) == set(AIMH5_CANONICAL_GROUPS)
    assert summ["has_integrals"] is True

    wf = WaveFunctionSAGASSCF(
        gas_spaces=[(2, 2, 2)],
        num_active_elec=2,
        mo_coeffs=mol.hartree_fock.mo_coeff,
        integral_generator=mol,
        n_roots=2,
        weights=[0.5, 0.5],
    )
    wf.run_optimization(orbital_optimization=True, tol=1e-10, is_silent=True)

    h5_ga = tmp_path / "h2_sagasscf_r0.aimh5"
    write_aimh5(h5_ga, wf, state=0, title="H2 SA-GASSCF root 0")
    with h5py.File(h5_ga, "r") as hf:
        assert set(AIMH5_CANONICAL_GROUPS).issubset(set(hf.keys()))
        assert "active_2rdm" in hf["rdm"]
        assert "state_specific_1rdm" in hf["rdm"]
        assert "state_ensemble" in hf["rdm"]
        assert int(hf["rdm/active_2rdm/n_active"][()]) == 2
        assert np.array_equal(hf["rdm/active_2rdm/active_mo_indices"][:], np.array([0, 1], dtype=np.int32))


def test_aimh5_thread_safe_project_container(tmp_path: Path) -> None:
    """Verify mutex-serialized multi-molecule project HDF5 writes across threads."""
    mol = sq.SlowQuant()
    mol.set_molecule("H 0.0 0.0 0.0; H 0.0 0.0 1.4;", distance_unit="bohr")
    mol.set_basis_set("STO-3G")
    mol.init_hartree_fock()
    mol.hartree_fock.run_restricted_hartree_fock()

    proj_h5 = tmp_path / "project.aimh5"

    def _worker(idx: int) -> str:
        return write_aimh5(proj_h5, mol.hartree_fock, mol_id=f"mol_{idx}", title=f"H2 copy {idx}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(4)))

    with h5py.File(proj_h5, "r") as hf:
        assert int(hf["project"].attrs["molecule_count"]) == 4
        for idx in range(4):
            assert f"mol_{idx}" in hf["molecules"]
