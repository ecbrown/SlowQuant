# type: ignore
from pathlib import Path

import numpy as np

import slowquant.SlowQuant as sq
from slowquant.aim import keith_type_to_lxyz, lxyz_to_keith_type, verify_wfx_orthonormality, write_wfx
from slowquant.unitary_coupled_cluster.sa_gasscf import WaveFunctionSAGASSCF


def test_keith_type_roundtrip_1_to_84() -> None:
    """Verify canonical Keith primitive type 1..84 roundtrip."""
    seen = set()
    for ptype in range(1, 85):
        lxyz = keith_type_to_lxyz(ptype)
        assert lxyz not in seen
        seen.add(lxyz)
        assert lxyz_to_keith_type(*lxyz) == ptype


def test_wfx_export_rhf_and_sagasscf(tmp_path: Path, monkeypatch) -> None:
    """Verify AIM-WFX-3.0 export, orthonormality, active 2-RDMs, and SLOWQUANT_AIM_EXPORT_DIR hook."""
    export_dir = tmp_path / "hook_out"
    monkeypatch.setenv("SLOWQUANT_AIM_EXPORT_DIR", str(export_dir))
    monkeypatch.setenv("SLOWQUANT_AIM_EXPORT_STEM", "h2_hook")

    mol = sq.SlowQuant()
    mol.set_molecule("H 0.0 0.0 0.0; H 0.0 0.0 1.4;", distance_unit="bohr")
    mol.set_basis_set("cc-pVDZ")
    mol.init_hartree_fock()
    mol.hartree_fock.run_restricted_hartree_fock()

    hooked_wfx = export_dir / "h2_hook.in.wfx"
    assert hooked_wfx.is_file()
    res_hf = verify_wfx_orthonormality(hooked_wfx, atol=1e-12)
    assert res_hf["passed"]

    monkeypatch.delenv("SLOWQUANT_AIM_EXPORT_DIR", raising=False)
    wf = WaveFunctionSAGASSCF(
        gas_spaces=[(2, 2, 2)],
        num_active_elec=2,
        mo_coeffs=mol.hartree_fock.mo_coeff,
        integral_generator=mol,
        n_roots=2,
        weights=[0.5, 0.5],
    )
    wf.run_optimization(orbital_optimization=True, tol=1e-10, is_silent=True)

    wfx_path = tmp_path / "h2_sagasscf_r0.in.wfx"
    write_wfx(wfx_path, wf, state=0, title="H2 SA-GASSCF root 0")
    res_ga = verify_wfx_orthonormality(wfx_path, atol=1e-12)
    assert res_ga["passed"]
    txt = wfx_path.read_text(encoding="utf-8")
    assert "<AIM Extended WFX Version>" in txt
    assert "<State Specific 1-RDMs>" in txt
    assert "<Active 2-RDMs>" in txt
    assert "<GAS Subspace Specification>" in txt
    assert "<End of WFX File>" in txt
