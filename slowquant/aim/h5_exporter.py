from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any

import h5py
import numpy as np

from slowquant.aim.wfx_exporter import (
    AIM_C_AU,
    AIM_WFX_VERSION,
    PGA_WFX_GENERATOR,
    PGA_WFX_VERSION,
    extract_wavefunction_payload,
    keith_type_to_lxyz,
)
from slowquant.molecule.moleculeclass import _Molecule

AIMH5_FORMAT = "aimh5"
AIMH5_FORMAT_NAME = "AIM HDF5"
AIMH5_FORMAT_VERSION = "1.0.0"
AIMH5_UNITS = "hartree_atomic_units"
AIMH5_LIBVER_ATTR = "V110"
AIMH5_PRODUCER = "SlowQuant"

AIMH5_CANONICAL_GROUPS: tuple[str, ...] = (
    "geometry",
    "system",
    "basis",
    "orbitals",
    "rdm",
    "fields",
    "multicomponent",
    "integrals",
    "approx_density",
    "aim",
    "metadata",
    "trajectory",
    "response",
    "wfx_passthrough",
)

_AIMH5_IO_LOCK = threading.RLock()


def _validate_mol_id(mol_id: str | None) -> str | None:
    if mol_id is None:
        return None
    mid = str(mol_id)
    if not mid or mid in (".", ".."):
        raise ValueError(f"Invalid AIM HDF5 molecule ID: {mol_id!r}")
    for ch in mid:
        if ch in ("/", "\\", "#") or ord(ch) < 0x20:
            raise ValueError(f"Invalid AIM HDF5 molecule ID: {mol_id!r}")
    return mid


def _split_h5_spec(h5_path: str | os.PathLike[str], mol_id: str | None = None) -> tuple[Path, str | None]:
    raw = os.fspath(h5_path)
    if mol_id is not None:
        return Path(raw), _validate_mol_id(mol_id)
    if "#" in raw:
        prefix, suffix = raw.rsplit("#", 1)
        if suffix and "/" not in suffix and "\\" not in suffix:
            plow = prefix.lower()
            if plow.endswith(".h5") or plow.endswith(".aimh5") or os.path.isfile(prefix):
                return Path(prefix), _validate_mol_id(suffix)
    return Path(raw), None


def _decode_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace").rstrip("\x00 ")
    return str(val).rstrip("\x00 ")


def _decode_str_array(arr: Any) -> list[str]:
    return [_decode_str(x) for x in np.asarray(arr).tolist()]


def _put_str_attr(loc: Any, name: str, val: Any) -> None:
    s = "" if val is None else str(val)
    loc.attrs[name] = np.bytes_(s)


def _put_str_scalar(parent: Any, name: str, val: Any) -> Any:
    s = "" if val is None else str(val)
    return parent.create_dataset(name, data=np.bytes_(s))


def _put_str_array(parent: Any, name: str, vals: list[str], min_len: int = 16) -> Any:
    enc = [str(v).strip().encode("utf-8") for v in vals]
    width = max(int(min_len), max((len(b) for b in enc), default=1), 1)
    arr = np.asarray(enc, dtype=f"|S{width}")
    return parent.create_dataset(name, data=arr)


def _replace_str_array(parent: Any, name: str, vals: list[str], min_len: int = 16) -> Any:
    if name in parent:
        del parent[name]
    return _put_str_array(parent, name, vals, min_len=min_len)


def _write_root_attrs(
    root: Any,
    container_kind: str,
    title_str: str | None = None,
    source_format: str | None = None,
) -> None:
    _put_str_attr(root, "format", AIMH5_FORMAT)
    _put_str_attr(root, "format_name", AIMH5_FORMAT_NAME)
    _put_str_attr(root, "format_version", AIMH5_FORMAT_VERSION)
    _put_str_attr(root, "container_kind", container_kind)
    _put_str_attr(root, "units", AIMH5_UNITS)
    root.attrs["index_base"] = np.int32(0)
    _put_str_attr(root, "producer", AIMH5_PRODUCER)
    _put_str_attr(root, "hdf5_libver", AIMH5_LIBVER_ATTR)
    if source_format is not None:
        _put_str_attr(root, "source_format", source_format)
    if title_str is not None:
        _put_str_attr(root, "title", title_str)


def _write_mol_attrs(grp: Any, title_str: str, source_format: str) -> None:
    _put_str_attr(grp, "format", AIMH5_FORMAT)
    _put_str_attr(grp, "format_name", AIMH5_FORMAT_NAME)
    _put_str_attr(grp, "format_version", AIMH5_FORMAT_VERSION)
    _put_str_attr(grp, "units", AIMH5_UNITS)
    grp.attrs["index_base"] = np.int32(0)
    _put_str_attr(grp, "producer", AIMH5_PRODUCER)
    _put_str_attr(grp, "hdf5_libver", AIMH5_LIBVER_ATTR)
    _put_str_attr(grp, "source_format", source_format)
    _put_str_attr(grp, "title", title_str)


def _open_write_target(
    h5_p: Path,
    mid: str | None,
    *,
    project_title: str | None = None,
    source_format: str = AIM_WFX_VERSION,
    title_str: str = "SlowQuant Wavefunction",
) -> tuple[h5py.File, Any, Path | None]:
    h5_p.parent.mkdir(parents=True, exist_ok=True)
    if mid is None:
        tmp_p = h5_p.with_name(f"{h5_p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        hf = h5py.File(tmp_p, "w", libver=("v110", "v110"))
        _write_root_attrs(hf, "single_molecule", title_str=title_str, source_format=source_format)
        return hf, hf, tmp_p

    mode = "a" if h5_p.is_file() else "w"
    hf = h5py.File(h5_p, mode, libver=("v110", "v110"))
    if "geometry" in hf and "molecules" not in hf:
        hf.close()
        raise ValueError(
            f"{h5_p} is an existing single-molecule aimh5 file; cannot add project molecule {mid!r}."
        )
    if "format" not in hf.attrs:
        _write_root_attrs(hf, "project", title_str=project_title or "SlowQuant AIM HDF5 Project")
    else:
        _put_str_attr(hf, "container_kind", "project")

    g_proj = hf.require_group("project")
    g_mols = hf.require_group("molecules")
    if mid in g_mols:
        del g_mols[mid]
    mol_root = g_mols.create_group(mid)
    _write_mol_attrs(mol_root, title_str, source_format)

    existing_ids: list[str] = []
    if "molecule_ids" in g_proj:
        existing_ids = [s for s in _decode_str_array(g_proj["molecule_ids"][:]) if s]
    if mid not in existing_ids:
        existing_ids.append(mid)
    _replace_str_array(g_proj, "molecule_ids", existing_ids, min_len=16)
    _put_str_attr(
        g_proj,
        "title",
        project_title or _decode_str(g_proj.attrs.get("title", "SlowQuant AIM HDF5 Project")),
    )
    if "active_molecule" not in g_proj.attrs or not _decode_str(g_proj.attrs["active_molecule"]):
        _put_str_attr(g_proj, "active_molecule", mid)
    g_proj.attrs["molecule_count"] = np.int32(len(existing_ids))
    return hf, mol_root, None


def _write_unrolled_primitives(
    g_basis: Any,
    sector: str,
    centers_0: np.ndarray,
    lxyz: np.ndarray,
    exps: np.ndarray,
) -> None:
    gs = g_basis.create_group(sector)
    gu = gs.create_group("unrolled_primitives")
    n_prim = int(len(exps))
    gu.create_dataset("n_primitives", data=np.int32(n_prim))
    if n_prim > 0:
        lxyz_arr = np.asarray(lxyz, dtype=np.int32).reshape(n_prim, 3)
        gu.create_dataset("center_index", data=np.asarray(centers_0, dtype=np.int32))
        gu.create_dataset("lx", data=lxyz_arr[:, 0])
        gu.create_dataset("ly", data=lxyz_arr[:, 1])
        gu.create_dataset("lz", data=lxyz_arr[:, 2])
        gu.create_dataset("exponents", data=np.asarray(exps, dtype=np.float64))


def _write_ao_integrals(g_int: Any, payload: dict[str, Any], include_2e: bool, tau: float) -> None:
    mol_obj = payload.get("mol_obj")
    int_obj = payload.get("int_obj")
    vnn = float(payload["geometry"]["vnn"])

    if isinstance(mol_obj, _Molecule) and int_obj is not None:
        nao = int(mol_obj.number_bf)
        s1 = np.asarray(int_obj.overlap_matrix, dtype=np.float64)
        t1 = np.asarray(int_obj.kinetic_energy_matrix, dtype=np.float64)
        v1 = np.asarray(int_obj.nuclear_attraction_matrix, dtype=np.float64)
        dip = np.stack(
            [
                np.asarray(int_obj.get_multipole_matrix(np.array([1, 0, 0])), dtype=np.float64),
                np.asarray(int_obj.get_multipole_matrix(np.array([0, 1, 0])), dtype=np.float64),
                np.asarray(int_obj.get_multipole_matrix(np.array([0, 0, 1])), dtype=np.float64),
            ],
            axis=0,
        )
        eri_full = np.asarray(int_obj.electron_repulsion_tensor, dtype=np.float64) if include_2e else None
    elif mol_obj is not None and hasattr(mol_obj, "intor_symmetric"):
        nao = int(mol_obj.nao)
        s1 = np.asarray(mol_obj.intor_symmetric("int1e_ovlp"), dtype=np.float64)
        t1 = np.asarray(mol_obj.intor_symmetric("int1e_kin"), dtype=np.float64)
        v1 = np.asarray(mol_obj.intor_symmetric("int1e_nuc"), dtype=np.float64)
        dip = np.asarray(mol_obj.intor("int1e_r", comp=3), dtype=np.float64)
        eri_full = np.asarray(mol_obj.intor("int2e", aosym="s1"), dtype=np.float64).reshape(nao, nao, nao, nao) if include_2e else None
    else:
        g_int.create_dataset("has_integrals", data=np.int32(0))
        return

    g_int.create_dataset("has_integrals", data=np.int32(1))
    _put_str_scalar(g_int, "basis_space", "contracted_ao")
    g_int.create_dataset("n_basis", data=np.int32(nao))
    _put_str_scalar(g_int, "eri_notation", "chemist_pq_rs")
    _put_str_scalar(g_int, "provider", AIMH5_PRODUCER)
    g_int.create_dataset("core_energy_hartree", data=np.float64(vnn))

    g1e = g_int.create_group("one_electron")
    g1e.create_dataset("overlap", data=s1)
    g1e.create_dataset("kinetic", data=t1)
    g1e.create_dataset("nuclear_attraction", data=v1)
    g1e.create_dataset("core_hamiltonian", data=t1 + v1)
    fock = payload.get("fock_matrix")
    if fock is not None and np.asarray(fock).shape == (nao, nao):
        g1e.create_dataset("fock", data=np.asarray(fock, dtype=np.float64))
    g1e.create_dataset("multipole_origin_bohr", data=np.zeros(3, dtype=np.float64))
    g1e.create_dataset("dipole", data=dip)

    if include_2e and eri_full is not None:
        idx_list = []
        val_list = []
        tau_f = float(tau)
        for p in range(nao):
            for q in range(p + 1):
                pq = (p * (p + 1)) // 2 + q
                for r in range(nao):
                    for s in range(r + 1):
                        rs = (r * (r + 1)) // 2 + s
                        if pq < rs:
                            continue
                        v = float(eri_full[p, q, r, s])
                        if abs(v) > tau_f:
                            idx_list.append((p, q, r, s))
                            val_list.append(v)
        g2e = g_int.create_group("two_electron")
        _put_str_scalar(g2e, "storage_mode", "sparse_coo")
        g2e.create_dataset("screening_threshold", data=np.float64(tau_f))
        g2e.create_dataset("n_nonzero", data=np.int64(len(val_list)))
        g2e.create_dataset("symmetry_fold", data=np.int32(8))
        if val_list:
            g2e.create_dataset("indices", data=np.asarray(idx_list, dtype=np.int32))
            g2e.create_dataset("values_re", data=np.asarray(val_list, dtype=np.float64))


def write_aimh5(
    h5_path: str | os.PathLike[str],
    obj: Any,
    *,
    mol_id: str | None = None,
    state: int | None = None,
    include_integrals: bool = True,
    include_2e: bool = False,
    tau: float = 1e-13,
    title: str | None = None,
    ext_fields: dict[str, Any] | None = None,
    project_title: str | None = None,
    occ_tol: float = 1e-14,
) -> str:
    """Export a SlowQuant SCF or correlated wavefunction to canonical 14-group ``aimh5`` v1.0 (V110)."""
    h5_p, mid = _split_h5_spec(h5_path, mol_id=mol_id)
    payload = extract_wavefunction_payload(obj, state=state, title=title, ext_fields=ext_fields, occ_tol=occ_tol)
    gmeta = payload["geometry"]
    n_at = int(gmeta["n_atoms"])
    n_prim = int(payload["prim_exponents"].size)
    lxyz = np.asarray([keith_type_to_lxyz(int(t)) for t in payload["prim_types"]], dtype=np.int32).reshape(n_prim, 3)

    with _AIMH5_IO_LOCK:
        hf, mol_root, tmp_p = _open_write_target(
            h5_p,
            mid,
            project_title=project_title,
            source_format=AIM_WFX_VERSION,
            title_str=payload["title"],
        )
        try:
            groups = {name: mol_root.create_group(name) for name in AIMH5_CANONICAL_GROUPS}

            # 1. /geometry
            g_geom = groups["geometry"]
            g_geom.create_dataset("n_atoms", data=np.int32(n_at))
            g_geom.create_dataset("atomic_numbers", data=np.asarray(gmeta["atomic_numbers"], dtype=np.float64))
            g_geom.create_dataset("nuclear_charges", data=np.asarray(gmeta["nuclear_charges"], dtype=np.float64))
            g_geom.create_dataset("coordinates_bohr", data=np.asarray(gmeta["nuclear_coords"], dtype=np.float64).reshape(n_at, 3))
            _put_str_array(g_geom, "nuclear_names", gmeta["nuclear_names"], min_len=8)
            _put_str_scalar(g_geom, "nuclear_charge_model", "POINT")

            # 2. /system
            g_sys = groups["system"]
            _put_str_scalar(g_sys, "title", payload["title"])
            _put_str_scalar(g_sys, "keywords", payload["keywords"])
            _put_str_scalar(g_sys, "model", payload["model"])
            g_sys.create_dataset("net_charge", data=np.float64(gmeta["net_charge"]))
            g_sys.create_dataset("n_electrons", data=np.float64(gmeta["n_electrons"]))
            g_sys.create_dataset("n_alpha_electrons", data=np.int32(gmeta["n_alpha"]))
            g_sys.create_dataset("n_beta_electrons", data=np.int32(gmeta["n_beta"]))
            g_sys.create_dataset("multiplicity", data=np.int32(payload["multiplicity"]))
            ef = np.zeros(3, dtype=np.float64)
            bf = np.zeros(3, dtype=np.float64)
            if ext_fields is not None:
                if ext_fields.get("E") is not None:
                    ef[:] = np.asarray(ext_fields["E"], dtype=np.float64)
                if ext_fields.get("B") is not None:
                    bf[:] = np.asarray(ext_fields["B"], dtype=np.float64)
            n_pert = 3 if (np.linalg.norm(ef) > 0.0 or np.linalg.norm(bf) > 0.0) else 0
            g_sys.create_dataset("n_perturbations", data=np.int32(n_pert))
            g_sys.create_dataset("energy_hartree", data=np.float64(payload["energy_tot"]))
            g_sys.create_dataset("virial_ratio", data=np.float64(payload["virial_ratio"]))
            g_sys.create_dataset("is_four_component", data=np.int32(0))
            g_sys.create_dataset("is_spinor", data=np.int32(0))
            g_sys.create_dataset("is_spin_free", data=np.int32(1))
            g_sys.create_dataset("c_au", data=np.float64(AIM_C_AU))
            _put_str_scalar(g_sys, "aim_extended_wfx_version", f"{AIM_WFX_VERSION}  {PGA_WFX_GENERATOR}")
            _put_str_scalar(g_sys, "pga_extended_wfx_version", f"{PGA_WFX_VERSION}  {PGA_WFX_GENERATOR}")
            g_sys.create_dataset(
                "pair_density_unavailable",
                data=np.int32(1 if payload["pair_density_unavailable"] else 0),
            )

            # 3. /basis
            _write_unrolled_primitives(
                groups["basis"],
                "electronic_scalar",
                np.asarray(payload["prim_centers"], dtype=np.int32) - 1,
                lxyz,
                payload["prim_exponents"],
            )

            # 4. /orbitals
            g_orb = groups["orbitals"]
            core_prim = np.asarray(payload["core_prim"], dtype=np.float64)
            n_occ_mo = int(core_prim.shape[1])
            g_orb.create_dataset("mo_count", data=np.int32(n_occ_mo))
            g_orb.create_dataset("occupations", data=np.asarray(payload["core_occ"], dtype=np.float64))
            g_orb.create_dataset("energies_hartree", data=np.asarray(payload["core_ene"], dtype=np.float64))
            _put_str_array(g_orb, "spin_types", payload["core_spins"], min_len=16)
            g_orb.create_dataset("prim_coeffs_re", data=np.ascontiguousarray(core_prim.T, dtype=np.float64))
            if payload["ext_mo_prim"] is not None:
                ext_c = np.asarray(payload["ext_mo_prim"], dtype=np.float64)
                g_orb.create_dataset("extended_mo_count", data=np.int32(ext_c.shape[1]))
                g_orb.create_dataset("extended_prim_coeffs_re", data=np.ascontiguousarray(ext_c.T, dtype=np.float64))

            # 5. /rdm
            g_rdm = groups["rdm"]
            if payload["state_ensemble"]:
                ens = payload["state_ensemble"]
                gens = g_rdm.create_group("state_ensemble")
                gens.create_dataset("state_count", data=np.int32(len(ens)))
                gens.create_dataset("state_index", data=np.asarray([int(s["state_idx"]) - 1 for s in ens], dtype=np.int32))
                gens.create_dataset("multiplicity", data=np.asarray([int(s["mult"]) for s in ens], dtype=np.int32))
                gens.create_dataset("irrep", data=np.asarray([int(s.get("irrep_id", 1)) for s in ens], dtype=np.int32))
                gens.create_dataset("weight", data=np.asarray([float(s["weight"]) for s in ens], dtype=np.float64))
                gens.create_dataset("energy_hartree", data=np.asarray([float(s["energy"]) for s in ens], dtype=np.float64))
                _put_str_array(gens, "label", [str(s["label"]) for s in ens], min_len=64)

            if payload["state_rdms"]:
                srdms = payload["state_rdms"]
                dim1 = int(srdms[0]["rdm"].shape[0])
                gss = g_rdm.create_group("state_specific_1rdm")
                gss.create_dataset("block_count", data=np.int32(len(srdms)))
                gss.create_dataset("dimension", data=np.int32(dim1))
                gss.create_dataset("state_index", data=np.asarray([int(b["state_idx"]) - 1 for b in srdms], dtype=np.int32))
                _put_str_array(gss, "kind", [str(b["kind"]) for b in srdms], min_len=32)
                gss.create_dataset("matrices", data=np.stack([np.asarray(b["rdm"], dtype=np.float64) for b in srdms], axis=0))

            if payload["active_2rdms"]:
                a2 = payload["active_2rdms"]
                aidx = [int(x) - 1 for x in a2["act_idx"]]
                n_act = len(aidx)
                ga2 = g_rdm.create_group("active_2rdm")
                ga2.create_dataset("n_active", data=np.int32(n_act))
                if n_act > 0 and a2.get("states"):
                    sts = a2["states"]
                    ga2.create_dataset("active_mo_indices", data=np.asarray(aidx, dtype=np.int32))
                    ga2.create_dataset("block_count", data=np.int32(len(sts)))
                    ga2.create_dataset("state_index", data=np.asarray([int(b["state_idx"]) - 1 for b in sts], dtype=np.int32))
                    ga2.create_dataset("tensors", data=np.stack([np.asarray(b["rdm2"], dtype=np.float64).ravel() for b in sts], axis=0))

            # 6. /fields
            g_fld = groups["fields"]
            g_fld.create_dataset("has_ext_field_frame", data=np.int32(0))
            g_fld.create_dataset("ext_efield_au", data=ef)
            g_fld.create_dataset("ext_bfield_au", data=bf)
            g_fld.create_dataset("london_giao", data=np.int32(0))

            # 7. /multicomponent
            groups["multicomponent"].create_dataset("n_species", data=np.int32(0))

            # 8. /integrals
            if include_integrals:
                _write_ao_integrals(groups["integrals"], payload, include_2e=include_2e, tau=tau)
            else:
                groups["integrals"].create_dataset("has_integrals", data=np.int32(0))

            # 9. /approx_density
            groups["approx_density"].attrs["present"] = np.int32(0)

            # 10. /aim
            g_aim = groups["aim"]
            _put_str_scalar(g_aim, "status", "pending")
            g_aim.create_dataset("has_topology", data=np.int32(0))
            g_aim.create_dataset("has_basins", data=np.int32(0))
            g_aim.create_dataset("has_iqa", data=np.int32(0))

            # 11. /metadata
            g_meta = groups["metadata"]
            _put_str_scalar(g_meta, "producer", AIMH5_PRODUCER)
            _put_str_scalar(g_meta, "format_version", AIMH5_FORMAT_VERSION)
            _put_str_scalar(g_meta, "wfx_source_tag", AIM_WFX_VERSION)

            # 12..14 /trajectory, /response, /wfx_passthrough exist cleanly
            hf.flush()
        finally:
            hf.close()
        if tmp_p is not None:
            os.replace(tmp_p, h5_p)
    return str(h5_p)


def read_aimh5_summary(h5_path: str | os.PathLike[str], mol_id: str | None = None) -> dict[str, Any]:
    """Read structural and AIM summary metadata from an ``aimh5`` v1.0 file."""
    h5_p, mid = _split_h5_spec(h5_path, mol_id=mol_id)
    with _AIMH5_IO_LOCK:
        with h5py.File(h5_p, "r") as hf:
            root = hf["molecules"][mid] if (mid is not None and "molecules" in hf) else hf
            groups = sorted(k for k in root.keys() if isinstance(root[k], h5py.Group))
            g_sys = root["system"]
            g_aim = root["aim"]
            return {
                "format": _decode_str(root.attrs.get("format", "")),
                "format_version": _decode_str(root.attrs.get("format_version", "")),
                "hdf5_libver": _decode_str(root.attrs.get("hdf5_libver", "")),
                "index_base": int(root.attrs.get("index_base", 0)),
                "groups": groups,
                "model": _decode_str(g_sys["model"][()]),
                "n_electrons": float(g_sys["n_electrons"][()]),
                "energy_hartree": float(g_sys["energy_hartree"][()]),
                "aim_status": _decode_str(g_aim["status"][()]),
                "has_integrals": bool(int(root["integrals"]["has_integrals"][()])),
            }
