/* Copyright (C) 2026 Eric Brown */
/*
 * slowquant_aim_bridge.c — Optional Direct libaim 0.0.1 ISO C17 Bridge (AIM_DIRECT=OFF by default)
 *
 * SPDX-License-Identifier: MIT
 */

#include "aim.h"

#include <stddef.h>
#include <stdint.h>

AIM_API int32_t sq_aim_version_packed(void)
{
    return aim_version_major() * 10000 + aim_version_minor() * 100 + aim_version_patch();
}

AIM_API int32_t sq_aim_run_raw_prims(
    int32_t n_threads,
    int32_t n_atoms,
    const double *nuclear_charges,
    const double *atom_xyz_bohr,
    int32_t n_prims,
    const int32_t *prim_center_0based,
    const int32_t *prim_keith_type,
    const double *prim_exponents,
    int32_t n_mo_core,
    const double *core_occ,
    const double *core_mo_prim_coeffs,
    int32_t n_mo_ext,
    const double *ext_mo_prim_coeffs_opt,
    const double *rdm1_ext_opt,
    int32_t n_inact,
    int32_t n_act,
    const int32_t *act_mo_idx_0based_opt,
    const double *rdm1_act_opt,
    const double *rdm2_act_chem_opt,
    int32_t compute_iqa,
    aim_atom_result *atoms_out,
    double *delta_pair_out,
    double *summary_out,
    aim_cp_search_report *cp_report_out)
{
    if (n_atoms < 1 || !nuclear_charges || !atom_xyz_bohr || !atoms_out) {
        return AIM_ERR_ARG;
    }

    int32_t status = AIM_OK;
    int32_t use_ext = (n_mo_ext > 0 && ext_mo_prim_coeffs_opt != NULL && rdm1_ext_opt != NULL);
    int32_t n_mo_use = use_ext ? n_mo_ext : n_mo_core;
    const double *c_use = use_ext ? ext_mo_prim_coeffs_opt : core_mo_prim_coeffs;

    double ortho_err = 0.0;
    int32_t perm_rep = 0;
    aim_wfn *wfn = aim_wfn_create_raw_prims(
        n_atoms,
        nuclear_charges,
        atom_xyz_bohr,
        n_prims,
        prim_center_0based,
        prim_keith_type,
        NULL,
        prim_exponents,
        n_mo_use,
        core_occ,
        c_use,
        use_ext ? rdm1_ext_opt : NULL,
        1,
        &ortho_err,
        &perm_rep,
        &status);
    if (!wfn) {
        return status != AIM_OK ? status : AIM_ERR_PARSE;
    }

    if (n_act > 0 && rdm1_act_opt && rdm2_act_chem_opt) {
        status = aim_wfn_set_active_2rdm(
            wfn,
            n_inact,
            NULL,
            n_act,
            act_mo_idx_0based_opt,
            ext_mo_prim_coeffs_opt,
            rdm1_act_opt,
            rdm2_act_chem_opt);
        if (status != AIM_OK) {
            aim_wfn_destroy(wfn);
            return status;
        }
    }

    int32_t backend = (n_threads == 1) ? AIM_EXEC_SERIAL : AIM_EXEC_OSTHREAD;
    aim_ctx *ctx = aim_ctx_create(backend, n_threads);
    if (!ctx) {
        aim_wfn_destroy(wfn);
        return AIM_ERR_NOMEM;
    }

    if (cp_report_out) {
        aim_cp dummy_cps[64];
        (void)aim_search_critical_points(ctx, wfn, NULL, 64, dummy_cps, cp_report_out);
    }

    int32_t n_unique = 0;
    status = aim_integrate_basins_sym(
        ctx,
        wfn,
        0,
        0,
        0,
        compute_iqa ? 1 : 0,
        AIM_SYM_MAXIMAL,
        1,
        atoms_out,
        &n_unique,
        delta_pair_out,
        summary_out);

    aim_ctx_destroy(ctx);
    aim_wfn_destroy(wfn);
    return status;
}
