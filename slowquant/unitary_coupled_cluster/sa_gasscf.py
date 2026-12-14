from __future__ import annotations

import itertools
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyscf
import scipy

from slowquant.aim.wfx_exporter import maybe_export_aim_from_env
from slowquant.molecularintegrals.integralfunctions import (
    one_electron_integral_transform,
    two_electron_integral_transform,
)
from slowquant.SlowQuant import SlowQuant
from slowquant.unitary_coupled_cluster.ci_spaces import CI_Info, generate_spin_strings
from slowquant.unitary_coupled_cluster.density_matrix import (
    get_electronic_energy,
    get_orbital_gradient,
)
from slowquant.unitary_coupled_cluster.integral_manager import IntegralManager
from slowquant.unitary_coupled_cluster.operator_state_algebra import (
    build_operator_matrix,
    expectation_value,
)
from slowquant.unitary_coupled_cluster.operators import Epq, epqrs, hamiltonian_0i_0a
from slowquant.unitary_coupled_cluster.optimizers import Optimizers

MAX_GAS_SUBSPACES = 8


@dataclass(frozen=True)
class GASSubspace:
    """Specification of a single Generalized Active Space (GAS) orbital subspace."""

    n_orbs: int
    min_elec: int
    max_elec: int
    label: str = ""

    def __post_init__(self) -> None:
        if self.n_orbs < 1:
            raise ValueError(f"GAS subspace must have at least 1 orbital, got {self.n_orbs}.")
        if self.min_elec < 0 or self.max_elec < self.min_elec or self.max_elec > 2 * self.n_orbs:
            raise ValueError(
                f"Invalid GAS occupation bounds ({self.min_elec}, {self.max_elec}) for {self.n_orbs} orbitals."
            )


def normalize_gas_spaces(
    gas_spaces: Sequence[GASSubspace | tuple[int, int, int] | tuple[int, tuple[int, int]]],
) -> tuple[GASSubspace, ...]:
    """Normalize and validate 1..8 GAS subspace specifications."""
    if not 1 <= len(gas_spaces) <= MAX_GAS_SUBSPACES:
        raise ValueError(f"N_GAS must be in 1..{MAX_GAS_SUBSPACES}, got {len(gas_spaces)}.")
    out: list[GASSubspace] = []
    for idx, spec in enumerate(gas_spaces):
        if isinstance(spec, GASSubspace):
            out.append(spec if spec.label else GASSubspace(spec.n_orbs, spec.min_elec, spec.max_elec, f"GAS{idx + 1}"))
        elif len(spec) == 3:
            n_orbs, min_e, max_e = int(spec[0]), int(spec[1]), int(spec[2])
            out.append(GASSubspace(n_orbs=n_orbs, min_elec=min_e, max_elec=max_e, label=f"GAS{idx + 1}"))
        elif len(spec) == 2 and isinstance(spec[1], (tuple, list)) and len(spec[1]) == 2:
            n_orbs = int(spec[0])
            min_e, max_e = int(spec[1][0]), int(spec[1][1])
            out.append(GASSubspace(n_orbs=n_orbs, min_elec=min_e, max_elec=max_e, label=f"GAS{idx + 1}"))
        else:
            raise ValueError(f"Unsupported GAS subspace specification at index {idx}: {spec!r}")
    return tuple(out)


def _enumerate_gas_occupations(
    gas_spaces: tuple[GASSubspace, ...],
    n_alpha: int,
    n_beta: int,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Enumerate valid per-GAS (alpha_counts, beta_counts) tuples."""
    n_gas = len(gas_spaces)
    results: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    suffix_min = [0] * (n_gas + 1)
    suffix_max = [0] * (n_gas + 1)
    suffix_cap = [0] * (n_gas + 1)
    for i in range(n_gas - 1, -1, -1):
        suffix_min[i] = suffix_min[i + 1] + gas_spaces[i].min_elec
        suffix_max[i] = suffix_max[i + 1] + gas_spaces[i].max_elec
        suffix_cap[i] = suffix_cap[i + 1] + gas_spaces[i].n_orbs

    a_counts = [0] * n_gas
    b_counts = [0] * n_gas

    def _dfs(idx: int, rem_a: int, rem_b: int) -> None:
        if idx == n_gas:
            if rem_a == 0 and rem_b == 0:
                results.append((tuple(a_counts), tuple(b_counts)))
            return
        rem_tot = rem_a + rem_b
        if rem_tot < suffix_min[idx] or rem_tot > suffix_max[idx]:
            return
        if rem_a > suffix_cap[idx] or rem_b > suffix_cap[idx]:
            return
        g = gas_spaces[idx]
        for na in range(min(g.n_orbs, rem_a) + 1):
            if rem_a - na > suffix_cap[idx + 1]:
                continue
            nb_lo = max(0, g.min_elec - na)
            nb_hi = min(g.n_orbs, rem_b, g.max_elec - na)
            for nb in range(nb_lo, nb_hi + 1):
                if rem_b - nb > suffix_cap[idx + 1]:
                    continue
                a_counts[idx] = na
                b_counts[idx] = nb
                _dfs(idx + 1, rem_a - na, rem_b - nb)

    _dfs(0, n_alpha, n_beta)
    return results


def build_gas_ci_info(
    num_inactive_orbs: int,
    gas_spaces: Sequence[GASSubspace | tuple[int, int, int] | tuple[int, tuple[int, int]]],
    num_virtual_orbs: int,
    num_active_elec_alpha: int,
    num_active_elec_beta: int,
) -> CI_Info:
    """Build CI_Info determinant indexing restricted by 1..8 GAS occupation bounds."""
    spaces = normalize_gas_spaces(gas_spaces)
    num_active_orbs = sum(g.n_orbs for g in spaces)
    n_act_elec = num_active_elec_alpha + num_active_elec_beta
    min_sum = sum(g.min_elec for g in spaces)
    max_sum = sum(g.max_elec for g in spaces)
    if not min_sum <= n_act_elec <= max_sum:
        raise ValueError(
            f"Active electron count {n_act_elec} incompatible with GAS bounds [{min_sum}, {max_sum}]."
        )

    occ_patterns = _enumerate_gas_occupations(spaces, num_active_elec_alpha, num_active_elec_beta)
    if not occ_patterns:
        raise ValueError("No valid determinants exist for the specified GAS occupation bounds and spin.")

    idx2det: list[int] = []
    det2idx: dict[int, int] = {}
    det_counter = 0

    for a_tuple, b_tuple in occ_patterns:
        a_blocks = [list(generate_spin_strings(g.n_orbs, na)) for g, na in zip(spaces, a_tuple)]
        b_blocks = [list(generate_spin_strings(g.n_orbs, nb)) for g, nb in zip(spaces, b_tuple)]
        for a_parts in itertools.product(*a_blocks):
            alpha_string = [bit for part in a_parts for bit in part]
            for b_parts in itertools.product(*b_blocks):
                beta_string = [bit for part in b_parts for bit in part]
                det_str = "".join(f"{a}{b}" for a, b in zip(alpha_string, beta_string))
                det = int(det_str, 2)
                if det not in det2idx:
                    det2idx[det] = det_counter
                    idx2det.append(det)
                    det_counter += 1

    return CI_Info(
        num_inactive_orbs,
        num_active_orbs,
        num_virtual_orbs,
        num_active_elec_alpha,
        num_active_elec_beta,
        np.array(idx2det, dtype=np.int64),
        det2idx,
    )


class WaveFunctionSAGASSCF:
    """State-averaged Generalized Active Space SCF (SA-GASSCF, N_GAS = 1..8) wave function."""

    def __init__(
        self,
        gas_spaces: Sequence[GASSubspace | tuple[int, int, int] | tuple[int, tuple[int, int]]],
        num_active_elec: int,
        mo_coeffs: np.ndarray,
        integral_generator: SlowQuant | pyscf.gto.mole.Mole,
        n_roots: int = 1,
        weights: Sequence[float] | None = None,
        multiplicity: int = 1,
        num_inactive_orbs: int | None = None,
        include_intra_gas_kappa: bool = False,
    ) -> None:
        """Initialize SA-GASSCF solver.

        Args:
            gas_spaces: Sequence of 1..8 GAS subspace specs ``(n_orbs, min_elec, max_elec)``.
            num_active_elec: Total number of active electrons.
            mo_coeffs: Initial spatial MO coefficients of shape ``(nao, nmo)``.
            integral_generator: SlowQuant instance or PySCF Mole instance.
            n_roots: Number of CI roots included in the state average.
            weights: Optional non-negative state weights (normalized automatically).
            multiplicity: Spin multiplicity ``2S + 1`` (default: 1).
            num_inactive_orbs: Optional doubly occupied inactive orbital count.
            include_intra_gas_kappa: Include redundant intra-GAS rotations (default: False).
        """
        if n_roots < 1:
            raise ValueError(f"n_roots must be >= 1, got {n_roots}.")
        if multiplicity < 1:
            raise ValueError(f"multiplicity must be >= 1, got {multiplicity}.")

        self.int_gen = IntegralManager(integral_generator)
        self._c_mo = np.array(mo_coeffs, dtype=np.float64, copy=True)
        self.num_orbs = len(self.int_gen.kinetic_energy)
        self.num_spin_orbs = 2 * self.num_orbs
        self.gas_spaces = normalize_gas_spaces(gas_spaces)
        self.n_gas = len(self.gas_spaces)
        self.num_active_orbs = sum(g.n_orbs for g in self.gas_spaces)
        self.num_active_spin_orbs = 2 * self.num_active_orbs
        self.num_active_elec = int(num_active_elec)
        self.multiplicity = int(multiplicity)
        self._include_intra_gas_kappa = bool(include_intra_gas_kappa)

        two_s = self.multiplicity - 1
        if (self.num_active_elec + two_s) % 2 != 0 or self.num_active_elec < two_s:
            raise ValueError(
                f"Active electron count {self.num_active_elec} incompatible with multiplicity {self.multiplicity}."
            )
        self.num_active_elec_alpha = (self.num_active_elec + two_s) // 2
        self.num_active_elec_beta = (self.num_active_elec - two_s) // 2

        total_elec = int(self.int_gen.num_elec)
        if num_inactive_orbs is None:
            rem_elec = total_elec - self.num_active_elec
            if rem_elec < 0 or rem_elec % 2 != 0:
                raise ValueError(
                    f"Cannot infer closed-shell inactive core for total_elec={total_elec}, active_elec={self.num_active_elec}."
                )
            self.num_inactive_orbs = rem_elec // 2
        else:
            self.num_inactive_orbs = int(num_inactive_orbs)

        if self.num_inactive_orbs < 0:
            raise ValueError(f"num_inactive_orbs must be >= 0, got {self.num_inactive_orbs}.")
        if self.num_inactive_orbs + self.num_active_orbs > self.num_orbs:
            raise ValueError(
                f"Inactive ({self.num_inactive_orbs}) + active ({self.num_active_orbs}) exceeds total orbitals ({self.num_orbs})."
            )
        self.num_virtual_orbs = self.num_orbs - self.num_inactive_orbs - self.num_active_orbs
        self.num_inactive_spin_orbs = 2 * self.num_inactive_orbs
        self.num_virtual_spin_orbs = 2 * self.num_virtual_orbs

        self.inactive_idx = list(range(self.num_inactive_orbs))
        self.active_idx = list(range(self.num_inactive_orbs, self.num_inactive_orbs + self.num_active_orbs))
        self.virtual_idx = list(range(self.num_inactive_orbs + self.num_active_orbs, self.num_orbs))

        # Partition active orbitals into GAS_0 .. GAS_{N_GAS - 1}
        self.gas_orb_ranges: list[tuple[int, int]] = []
        self.space_id = [-1] * self.num_inactive_orbs
        cursor = self.num_inactive_orbs
        for g_idx, g in enumerate(self.gas_spaces):
            self.gas_orb_ranges.append((cursor, cursor + g.n_orbs))
            self.space_id.extend([g_idx] * g.n_orbs)
            cursor += g.n_orbs
        self.space_id.extend([self.n_gas] * self.num_virtual_orbs)

        # Non-redundant orbital rotations (includes inter-GAS GAS_I <-> GAS_J for I != J)
        self._kappa: list[float] = []
        self._kappa_old: list[float] = []
        kappa_idx: list[tuple[int, int]] = []
        inter_gas_kappa_idx: list[tuple[int, int]] = []
        kappa_redundant_idx: list[tuple[int, int]] = []
        for p in range(self.num_orbs):
            for q in range(p + 1, self.num_orbs):
                sp_p = self.space_id[p]
                sp_q = self.space_id[q]
                if sp_p == sp_q:
                    if not (self._include_intra_gas_kappa and 0 <= sp_p < self.n_gas):
                        kappa_redundant_idx.append((p, q))
                        continue
                self._kappa.append(0.0)
                self._kappa_old.append(0.0)
                kappa_idx.append((p, q))
                if 0 <= sp_p < self.n_gas and 0 <= sp_q < self.n_gas and sp_p != sp_q:
                    inter_gas_kappa_idx.append((p, q))

        self.kappa_idx = np.array(kappa_idx, dtype=int).reshape(-1, 2)
        self.inter_gas_kappa_idx = np.array(inter_gas_kappa_idx, dtype=int).reshape(-1, 2)
        self.kappa_redundant_idx = np.array(kappa_redundant_idx, dtype=int).reshape(-1, 2)

        # Determinant basis
        self.ci_info = build_gas_ci_info(
            self.num_inactive_orbs,
            self.gas_spaces,
            self.num_virtual_orbs,
            self.num_active_elec_alpha,
            self.num_active_elec_beta,
        )
        self.num_det = len(self.ci_info.idx2det)

        self.n_roots = int(n_roots)
        if self.n_roots > self.num_det:
            raise ValueError(
                f"Requested n_roots={self.n_roots} exceeds GAS determinant count {self.num_det}."
            )
        if weights is None:
            self.weights = np.full(self.n_roots, 1.0 / self.n_roots, dtype=np.float64)
        else:
            w_arr = np.asarray(weights, dtype=np.float64)
            if w_arr.shape != (self.n_roots,) or np.any(w_arr < 0.0) or float(np.sum(w_arr)) <= 0.0:
                raise ValueError(f"Invalid SA weights for {self.n_roots} roots: {weights!r}")
            self.weights = w_arr / float(np.sum(w_arr))

        self._h_mo: np.ndarray | None = None
        self._g_mo: np.ndarray | None = None
        self._ci_coeffs: np.ndarray | None = None
        self._state_energies: np.ndarray | None = None
        self._state_rdm1_cache: dict[int, np.ndarray] = {}
        self._state_rdm2_cache: dict[int, np.ndarray] = {}
        self._sa_rdm1: np.ndarray | None = None
        self._sa_rdm2: np.ndarray | None = None
        self.num_energy_evals = 0
        self.converged = False

    @property
    def kappa(self) -> list[float]:
        """Get current orbital rotation parameters."""
        return self._kappa.copy()

    @kappa.setter
    def kappa(self, k: Sequence[float]) -> None:
        """Set orbital rotation parameters and move expansion point."""
        if len(k) != len(self._kappa):
            raise ValueError(f"Expected {len(self._kappa)} kappa parameters, got {len(k)}.")
        self._h_mo = None
        self._g_mo = None
        self._kappa = [float(x) for x in k]
        self._c_mo = self.c_mo
        self._kappa_old = self.kappa

    @property
    def c_mo(self) -> np.ndarray:
        """Get spatial MO coefficients after applying current orbital rotation."""
        kappa_mat = np.zeros_like(self._c_mo)
        if len(self._kappa) > 0:
            diff = np.asarray(self._kappa, dtype=np.float64) - np.asarray(self._kappa_old, dtype=np.float64)
            if np.max(np.abs(diff)) > 0.0:
                for dk, (p, q) in zip(diff, self.kappa_idx):
                    kappa_mat[p, q] = dk
                    kappa_mat[q, p] = -dk
        return np.matmul(self._c_mo, scipy.linalg.expm(-kappa_mat))

    @property
    def h_mo(self) -> np.ndarray:
        """Get one-electron Hamiltonian integrals in MO basis."""
        if self._h_mo is None:
            self._h_mo = one_electron_integral_transform(self.c_mo, self.int_gen.h_ao)
        return self._h_mo

    @property
    def g_mo(self) -> np.ndarray:
        """Get two-electron Hamiltonian integrals in MO basis."""
        if self._g_mo is None:
            self._g_mo = two_electron_integral_transform(self.c_mo, self.int_gen.electron_electron_repulsion)
        return self._g_mo

    def _invalidate_ci_cache(self) -> None:
        self._ci_coeffs = None
        self._state_energies = None
        self._state_rdm1_cache.clear()
        self._state_rdm2_cache.clear()
        self._sa_rdm1 = None
        self._sa_rdm2 = None

    def solve_ci(self) -> tuple[np.ndarray, np.ndarray]:
        """Diagonalize the GAS CI Hamiltonian for the lowest ``n_roots`` eigenstates."""
        ham_folded = hamiltonian_0i_0a(
            self.h_mo,
            self.g_mo,
            self.num_inactive_orbs,
            self.num_active_orbs,
        ).get_folded_operator(
            self.num_inactive_orbs,
            self.num_active_orbs,
            self.num_virtual_orbs,
        )
        h_mat = build_operator_matrix(ham_folded, self.ci_info, do_unsafe=True)
        h_mat = 0.5 * (h_mat + h_mat.T)
        evals, evecs = scipy.linalg.eigh(h_mat, subset_by_index=[0, self.n_roots - 1])
        self._state_energies = np.asarray(evals, dtype=np.float64)
        self._ci_coeffs = np.asarray(evecs.T, dtype=np.float64)
        self._state_rdm1_cache.clear()
        self._state_rdm2_cache.clear()
        self._sa_rdm1 = None
        self._sa_rdm2 = None
        self.num_energy_evals += self.n_roots
        return self._state_energies, self._ci_coeffs

    @property
    def ci_coeffs(self) -> np.ndarray:
        """CI coefficient array of shape ``(n_roots, num_det)``."""
        if self._ci_coeffs is None:
            self.solve_ci()
        assert self._ci_coeffs is not None
        return self._ci_coeffs

    @property
    def energy_states(self) -> np.ndarray:
        """State-specific electronic energies in Hartree."""
        if self._state_energies is None:
            self.solve_ci()
        assert self._state_energies is not None
        return self._state_energies

    @property
    def total_energies(self) -> np.ndarray:
        """State-specific total energies (electronic + nuclear repulsion) in Hartree."""
        return self.energy_states + float(self.int_gen.nuclear_nuclear_repulsion)

    @property
    def sa_energy(self) -> float:
        """State-averaged electronic energy in Hartree."""
        return float(np.dot(self.weights, self.energy_states))

    @property
    def sa_total_energy(self) -> float:
        """State-averaged total energy in Hartree."""
        return float(np.dot(self.weights, self.total_energies))

    def state_rdm1(self, state_idx: int) -> np.ndarray:
        """Compute spin-summed active 1-RDM ``Gamma1[p, q] = <I | E_{pq} | I>`` for root ``state_idx``."""
        idx = int(state_idx)
        if not 0 <= idx < self.n_roots:
            raise IndexError(f"state_idx {idx} out of range [0, {self.n_roots}).")
        if idx not in self._state_rdm1_cache:
            c_state = self.ci_coeffs[idx]
            d1 = np.zeros((self.num_active_orbs, self.num_active_orbs), dtype=np.float64)
            for p in range(self.num_active_orbs):
                for q in range(p + 1):
                    val = expectation_value(
                        c_state,
                        [Epq(p, q)],
                        c_state,
                        self.ci_info,
                        do_folding=False,
                        do_unsafe=True,
                    )
                    d1[p, q] = val
                    d1[q, p] = val
            self._state_rdm1_cache[idx] = d1
        return self._state_rdm1_cache[idx]

    def state_rdm2(self, state_idx: int) -> np.ndarray:
        """Compute chemist active 2-RDM ``Gamma2[p, q, r, s] = <I | e_{pqrs} | I>`` for root ``state_idx``."""
        idx = int(state_idx)
        if not 0 <= idx < self.n_roots:
            raise IndexError(f"state_idx {idx} out of range [0, {self.n_roots}).")
        if idx not in self._state_rdm2_cache:
            c_state = self.ci_coeffs[idx]
            n_act = self.num_active_orbs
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
                            val = expectation_value(
                                c_state,
                                [epqrs(p, q, r, s)],
                                c_state,
                                self.ci_info,
                                do_folding=False,
                                do_unsafe=True,
                            )
                            d2[p, q, r, s] = val
                            d2[r, s, p, q] = val
                            d2[q, p, s, r] = val
                            d2[s, r, q, p] = val
            self._state_rdm2_cache[idx] = d2
        return self._state_rdm2_cache[idx]

    def state_full_rdm1(self, state_idx: int) -> np.ndarray:
        """Compute full-MO spin-summed 1-RDM of shape ``(num_orbs, num_orbs)`` for root ``state_idx``."""
        d_full = np.zeros((self.num_orbs, self.num_orbs), dtype=np.float64)
        if self.num_inactive_orbs > 0:
            d_full[: self.num_inactive_orbs, : self.num_inactive_orbs] = 2.0 * np.eye(
                self.num_inactive_orbs, dtype=np.float64
            )
        if self.num_active_orbs > 0:
            i0 = self.num_inactive_orbs
            i1 = i0 + self.num_active_orbs
            d_full[i0:i1, i0:i1] = self.state_rdm1(state_idx)
        return 0.5 * (d_full + d_full.T)

    @property
    def rdm1(self) -> np.ndarray:
        """State-averaged active 1-RDM."""
        if self._sa_rdm1 is None:
            sa1 = np.zeros((self.num_active_orbs, self.num_active_orbs), dtype=np.float64)
            for r_idx, w in enumerate(self.weights):
                sa1 += float(w) * self.state_rdm1(r_idx)
            self._sa_rdm1 = sa1
        return self._sa_rdm1

    @property
    def rdm2(self) -> np.ndarray:
        """State-averaged active 2-RDM in chemist ``(pq|rs)`` notation."""
        if self._sa_rdm2 is None:
            n_act = self.num_active_orbs
            sa2 = np.zeros((n_act, n_act, n_act, n_act), dtype=np.float64)
            for r_idx, w in enumerate(self.weights):
                sa2 += float(w) * self.state_rdm2(r_idx)
            self._sa_rdm2 = sa2
        return self._sa_rdm2

    @property
    def full_rdm1(self) -> np.ndarray:
        """State-averaged full-MO 1-RDM."""
        d_full = np.zeros((self.num_orbs, self.num_orbs), dtype=np.float64)
        if self.num_inactive_orbs > 0:
            d_full[: self.num_inactive_orbs, : self.num_inactive_orbs] = 2.0 * np.eye(
                self.num_inactive_orbs, dtype=np.float64
            )
        if self.num_active_orbs > 0:
            i0 = self.num_inactive_orbs
            i1 = i0 + self.num_active_orbs
            d_full[i0:i1, i0:i1] = self.rdm1
        return 0.5 * (d_full + d_full.T)

    @property
    def state_ensemble(self) -> list[dict[str, Any]]:
        """State ensemble metadata suitable for WFX / AIM HDF5 export."""
        tots = self.total_energies
        return [
            {
                "state_idx": r + 1,
                "mult": self.multiplicity,
                "irrep_id": 1,
                "weight": float(self.weights[r]),
                "energy": float(tots[r]),
                "label": f"Root_{r + 1}",
            }
            for r in range(self.n_roots)
        ]

    def orbital_gradient(self) -> np.ndarray:
        """Evaluate analytic state-averaged orbital gradient ``dE_SA / dkappa``."""
        if len(self.kappa_idx) == 0:
            return np.zeros(0, dtype=np.float64)
        return get_orbital_gradient(
            self.h_mo,
            self.g_mo,
            self.kappa_idx,
            self.num_inactive_orbs,
            self.num_active_orbs,
            self.rdm1,
            self.rdm2,
        )

    def run_optimization(
        self,
        optimizer_name: str = "l-bfgs-b",
        orbital_optimization: bool = True,
        tol: float = 1e-10,
        maxiter: int = 200,
        max_macro: int = 50,
        is_silent: bool = False,
    ) -> float:
        """Run two-step alternating CI + inter-GAS orbital optimization.

        Args:
            optimizer_name: SciPy optimizer name (default: ``'l-bfgs-b'``).
            orbital_optimization: Whether to optimize orbital rotations ``kappa``.
            tol: Convergence tolerance on state-averaged energy.
            maxiter: Maximum microiterations per orbital optimization step.
            max_macro: Maximum macroiterations.
            is_silent: Suppress iteration output.

        Returns:
            Converged state-averaged electronic energy in Hartree.
        """
        self.converged = False
        e_old = 1e30
        grad_tol = max(1e-7, float(tol) ** 0.5)

        for macro in range(int(max_macro)):
            t0 = time.time()
            self.solve_ci()
            e_ci = self.sa_energy

            if not orbital_optimization or len(self.kappa_idx) == 0:
                self.converged = True
                break

            rdm1_fixed = np.array(self.rdm1, dtype=np.float64, copy=True)
            rdm2_fixed = np.array(self.rdm2, dtype=np.float64, copy=True)
            g_init = self.orbital_gradient()
            g_norm = float(np.max(np.abs(g_init))) if g_init.size > 0 else 0.0
            if abs(e_ci - e_old) < tol and g_norm < grad_tol:
                self.converged = True
                break

            def _orb_energy(k_vals: list[float]) -> float:
                self.kappa = k_vals
                return float(
                    get_electronic_energy(
                        self.h_mo,
                        self.g_mo,
                        self.num_inactive_orbs,
                        self.num_active_orbs,
                        rdm1_fixed,
                        rdm2_fixed,
                    )
                )

            def _orb_grad(k_vals: list[float]) -> np.ndarray:
                self.kappa = k_vals
                return get_orbital_gradient(
                    self.h_mo,
                    self.g_mo,
                    self.kappa_idx,
                    self.num_inactive_orbs,
                    self.num_active_orbs,
                    rdm1_fixed,
                    rdm2_fixed,
                )

            opt = Optimizers(
                _orb_energy,
                optimizer_name,
                grad=_orb_grad,
                maxiter=maxiter,
                tol=tol,
                is_silent=True,
            )
            res = opt.minimize([0.0] * len(self.kappa_idx))
            self.kappa = res.x.tolist()
            for i in range(len(self._kappa)):
                self._kappa[i] = 0.0
                self._kappa_old[i] = 0.0
            self._invalidate_ci_cache()
            self.solve_ci()
            e_new = self.sa_energy
            g_after = self.orbital_gradient()
            g_after_norm = float(np.max(np.abs(g_after))) if g_after.size > 0 else 0.0
            if not is_silent:
                dt = time.time() - t0
                print(
                    f"SA-GASSCF macro {macro + 1:3d} | dt={dt:6.2f}s | E_SA={e_new:18.12f} | |g|_inf={g_after_norm:.3e}"
                )
            if abs(e_new - e_old) < tol and g_after_norm < grad_tol:
                self.converged = True
                break
            e_old = e_new

        maybe_export_aim_from_env(self)
        return self.sa_energy
