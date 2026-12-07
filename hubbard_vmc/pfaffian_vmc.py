"""
Exact SU(2) Total-Spin Singlet (S=0) + Spatial Momentum Pfaffian mVMC Engine
with Stochastic Reconfiguration (SR) and Exact 1-Step Variational Lanczos.

Wavefunction Ansatz (for N_up == N_dn == N_p):
    |Psi_0> = P_G P_{Jn} P_{Js} P_{DH} [ sum_{s=0}^{N_sp-1} chi_s L_s ]
              [ (1/2) int_0^pi d(beta) sin(beta) exp(-i beta S_y) ] |phi_pair(F)>

Exact Gauss-Legendre quadrature over u = cos(beta) in [-1, 1] with N_beta nodes
eliminates all spin contamination S = 1, 2, ..., (2*N_beta - 1) identically:
    N_beta = 3 -> exact projection through S = 5  (<S^2> ~ 0)
    N_beta = 4 -> exact projection through S = 7  (<S^2> = 0 to machine precision)

Each combined symmetry branch g = (s, b) is represented by a single real 2N x 2N
skew-symmetric pair matrix X^{(g)}:
    X^{(g)}_{uu} = -2 c_b s_b F^{(s,A)},     X^{(g)}_{dd} = +2 c_b s_b F^{(s,A)},
    X^{(g)}_{ud} = c_b^2 F^{(s)} + s_b^2 F^{(s)T},   X^{(g)}_{du} = -(X^{(g)}_{ud})^T
where F^{(s)}_{ij} = F_{pi_s(i), pi_s(j)} and F^{(s,A)} = 0.5 * (F^{(s)} - F^{(s)T}).

Fast O(N_e) rank-1 Pfaffian ratios, O(N_e^2) skew-symmetric inverse updates,
singularity-free exact rank-2 Pfaffian ratios (for spin-exchange S+_i S-_j and
d-wave singlet pairing Phi_bond), signed group-orbit sublattice parameter tying,
and pure-Numba nogil ThreadPoolExecutor parallelism.
"""

import math
import time
import numpy as np
from numba import njit, int64, uint64
from scipy.linalg import cho_factor, cho_solve

from lattice import Lattice
from vmc import (
    _EXECUTOR,
    _rng_uniform,
    _rng_randint,
    _compute_dh_features,
    _compute_log_corr_full,
    _single_hop_log_corr_ratio,
    _two_hop_log_corr_ratio,
    _lu_slogdet_and_inv,
    _compute_branch_weights,
)


# =============================================================================
# LOW-LEVEL PURE-NUMBA PFAFFIAN & SKEW-SYMMETRIC LINEAR ALGEBRA KERNELS
# =============================================================================

@njit(cache=True)
def _pfaffian_slog(X: np.ndarray):
    """
    Pure-Numba Parlett-Reid algorithm with partial pivoting for a real 2n x 2n
    skew-symmetric matrix X (X^T = -X).
    Returns (sign, log_abs_pf). Returns (0.0, -1e300) if singular.
    """
    n = X.shape[0]
    M = X.copy()
    sign = 1.0
    logabs = 0.0

    for k in range(0, n, 2):
        # Find pivot with largest |M[j, k]| for j >= k + 1
        kp = k + 1
        max_val = abs(M[k + 1, k])
        for j in range(k + 2, n):
            v = abs(M[j, k])
            if v > max_val:
                max_val = v
                kp = j

        if max_val < 1e-15:
            return 0.0, -1e300

        if kp != k + 1:
            sign = -sign
            # Swap rows k+1 and kp
            for j in range(k, n):
                tmp = M[k + 1, j]
                M[k + 1, j] = M[kp, j]
                M[kp, j] = tmp
            # Swap cols k+1 and kp
            for i in range(k, n):
                tmp = M[i, k + 1]
                M[i, k + 1] = M[i, kp]
                M[i, kp] = tmp

        piv = M[k, k + 1]
        apiv = abs(piv)
        if apiv < 1e-15:
            return 0.0, -1e300
        if piv < 0.0:
            sign = -sign
        logabs += math.log(apiv)

        if k + 2 < n:
            inv_p = 1.0 / piv
            for i in range(k + 2, n):
                vi = M[k, i] * inv_p
                wi = M[k + 1, i]
                for j in range(i + 1, n):
                    val = M[i, j] + wi * (M[k, j] * inv_p) - vi * M[k + 1, j]
                    M[i, j] = val
                    M[j, i] = -val

    return sign, logabs


@njit(cache=True)
def _pfaffian_slog_and_inv(X: np.ndarray, Xinv: np.ndarray):
    """
    Compute (sign_pf, log_abs_pf) via Parlett-Reid and skew-symmetric inverse X^{-1}
    into Xinv in-place. Zero BLAS calls -> 100% nogil thread-safe.
    """
    sign_pf, logabs_pf = _pfaffian_slog(X)
    if abs(sign_pf) < 0.5:
        Xinv[:, :] = 0.0
        return 0.0, -1e300

    s_det, _ = _lu_slogdet_and_inv(X, Xinv)
    if abs(s_det) < 0.5:
        Xinv[:, :] = 0.0
        return 0.0, -1e300

    # Enforce exact skew-symmetry on Xinv to eliminate rounding drift
    n = X.shape[0]
    for i in range(n):
        Xinv[i, i] = 0.0
        for j in range(i + 1, n):
            v = 0.5 * (Xinv[i, j] - Xinv[j, i])
            Xinv[i, j] = v
            Xinv[j, i] = -v

    return sign_pf, logabs_pf


@njit(cache=True)
def _build_X_and_inv_all(X_sym: np.ndarray, idx: np.ndarray,
                         X_all: np.ndarray, Xinv_all: np.ndarray,
                         logabs_all: np.ndarray, sign_all: np.ndarray):
    """Build 2Np x 2Np skew-symmetric matrices X^{(g)} and their inverses for all branches g."""
    G = X_sym.shape[0]
    ne = len(idx)
    for g in range(G):
        for a in range(ne):
            ia = idx[a]
            X_all[g, a, a] = 0.0
            for b in range(a + 1, ne):
                v = X_sym[g, ia, idx[b]]
                X_all[g, a, b] = v
                X_all[g, b, a] = -v
        s, lp = _pfaffian_slog_and_inv(X_all[g], Xinv_all[g])
        sign_all[g] = s
        logabs_all[g] = lp


@njit(cache=True)
def _pfaffian_ratio_rank1_all(k: int, new_orb: int, idx: np.ndarray,
                              X_sym: np.ndarray, Xinv_all: np.ndarray,
                              chi_sym: np.ndarray, logabs_all: np.ndarray,
                              sign_all: np.ndarray, weights: np.ndarray,
                              Z_curr: float, ratios_out: np.ndarray) -> float:
    """
    Exact O(G * N_e) Pfaffian ratio sum_g chi_g Pf(X'^{(g)}) / sum_g chi_g Pf(X^{(g)})
    when electron at slot `k` moves to spin-orbital `new_orb` (in 0..2N-1).
    Handles singular branches transparently via direct Parlett-Reid fallback.
    """
    G = X_sym.shape[0]
    ne = len(idx)
    has_singular = False
    for g in range(G):
        if abs(sign_all[g]) < 0.5:
            has_singular = True
            break

    if not has_singular:
        tot = 0.0
        for g in range(G):
            # r_g = -sum_j Xinv[g, k, j] * v[j], where v[j] = X_sym[g, new_orb, idx[j]] (j != k)
            acc = 0.0
            for j in range(ne):
                if j != k:
                    acc += Xinv_all[g, k, j] * X_sym[g, new_orb, idx[j]]
            r = -acc
            ratios_out[g] = r
            tot += weights[g] * r
        return tot

    # Exact fallback when one or more branches are singular on current configuration
    max_ld = -1e300
    for g in range(G):
        if abs(sign_all[g]) > 0.5 and logabs_all[g] > max_ld:
            max_ld = logabs_all[g]

    new_idx = idx.copy()
    new_idx[k] = new_orb
    tmpX = np.empty((ne, ne), dtype=np.float64)
    new_signs = np.empty(G, dtype=np.float64)
    new_logs = np.empty(G, dtype=np.float64)
    for g in range(G):
        if abs(sign_all[g]) > 0.5:
            acc = 0.0
            for j in range(ne):
                if j != k:
                    acc += Xinv_all[g, k, j] * X_sym[g, new_orb, idx[j]]
            r = -acc
            ratios_out[g] = r
            if abs(r) > 1e-15:
                new_signs[g] = sign_all[g] * (1.0 if r > 0.0 else -1.0)
                new_logs[g] = logabs_all[g] + math.log(abs(r))
            else:
                new_signs[g] = 0.0
                new_logs[g] = -1e300
        else:
            ratios_out[g] = 0.0
            for a in range(ne):
                ia = new_idx[a]
                tmpX[a, a] = 0.0
                for b in range(a + 1, ne):
                    v = X_sym[g, ia, new_idx[b]]
                    tmpX[a, b] = v
                    tmpX[b, a] = -v
            ns, nl = _pfaffian_slog(tmpX)
            new_signs[g] = ns
            new_logs[g] = nl

    Z_new = 0.0
    for g in range(G):
        if abs(new_signs[g]) > 0.5:
            diff = new_logs[g] - max_ld
            if diff > 500.0:
                diff = 500.0
            Z_new += chi_sym[g] * new_signs[g] * math.exp(diff)
    return Z_new / Z_curr


@njit(cache=True)
def _pfaffian_update_rank1_all(k: int, new_orb: int, idx: np.ndarray,
                               X_sym: np.ndarray, X_all: np.ndarray,
                               Xinv_all: np.ndarray, logabs_all: np.ndarray,
                               sign_all: np.ndarray, ratios: np.ndarray):
    """
    Exact O(G * N_e^2) skew-symmetric inverse update when slot `k` moves to `new_orb`.
    Rebuilds from scratch on any branch where |r_g| < 1e-7 or was previously singular.
    """
    G = X_sym.shape[0]
    ne = len(idx)
    idx[k] = new_orb
    u_buf = np.empty(ne, dtype=np.float64)
    p_buf = np.empty(ne, dtype=np.float64)

    for g in range(G):
        # Update X_all row k and col k
        X_all[g, k, k] = 0.0
        for j in range(ne):
            if j != k:
                v = X_sym[g, new_orb, idx[j]]
                X_all[g, k, j] = v
                X_all[g, j, k] = -v

        r = ratios[g]
        if abs(sign_all[g]) > 0.5 and abs(r) > 1e-7:
            # u_i = sum_m Xinv[g, i, m] * v[m], p_i = Xinv[g, i, k]
            for i in range(ne):
                p_buf[i] = Xinv_all[g, i, k]
                acc = 0.0
                for m in range(ne):
                    if m != k:
                        acc += Xinv_all[g, i, m] * X_all[g, k, m]
                u_buf[i] = acc
            u_buf[k] += 1.0  # u + e_k
            inv_r = 1.0 / r
            for i in range(ne):
                pi = p_buf[i] * inv_r
                ui = u_buf[i] * inv_r
                Xinv_all[g, i, i] = 0.0
                for j in range(i + 1, ne):
                    val = Xinv_all[g, i, j] + pi * u_buf[j] - ui * p_buf[j]
                    Xinv_all[g, i, j] = val
                    Xinv_all[g, j, i] = -val
            if r < 0.0:
                sign_all[g] = -sign_all[g]
            logabs_all[g] += math.log(abs(r))
        else:
            s, lp = _pfaffian_slog_and_inv(X_all[g], Xinv_all[g])
            sign_all[g] = s
            logabs_all[g] = lp


@njit(cache=True)
def _pfaffian_ratio_rank2_all(k1: int, new_orb1: int, k2: int, new_orb2: int,
                              idx: np.ndarray, X_sym: np.ndarray, Xinv_all: np.ndarray,
                              chi_sym: np.ndarray, logabs_all: np.ndarray,
                              sign_all: np.ndarray, weights: np.ndarray,
                              Z_curr: float) -> float:
    """
    Exact singularity-free rank-2 Pfaffian ratio when slots `k1` and `k2` (k1 != k2)
    simultaneously move to spin-orbitals `new_orb1` and `new_orb2`:
        r_g = u1[k1]*u2[k2] - u1[k2]*u2[k1] - Xinv[k2, k1] * (v2 . u1 - x12)
    where v1[j] = X_sym[g, new_orb1, idx'[j]], v2[j] = X_sym[g, new_orb2, idx'[j]],
    x12 = X_sym[g, new_orb1, new_orb2], u1 = Xinv @ v1, u2 = Xinv @ v2.
    """
    G = X_sym.shape[0]
    ne = len(idx)
    has_singular = False
    for g in range(G):
        if abs(sign_all[g]) < 0.5:
            has_singular = True
            break

    v1 = np.empty(ne, dtype=np.float64)
    v2 = np.empty(ne, dtype=np.float64)

    if not has_singular:
        tot = 0.0
        for g in range(G):
            x12 = X_sym[g, new_orb1, new_orb2]
            for j in range(ne):
                if j == k1:
                    v1[j] = 0.0
                    v2[j] = -x12
                elif j == k2:
                    v1[j] = x12
                    v2[j] = 0.0
                else:
                    oj = idx[j]
                    v1[j] = X_sym[g, new_orb1, oj]
                    v2[j] = X_sym[g, new_orb2, oj]

            # u1 = Xinv @ v1, u2_k1 = (Xinv @ v2)[k1], u2_k2 = (Xinv @ v2)[k2], dot_v2_u1 = v2 . u1
            u1_k1 = 0.0
            u1_k2 = 0.0
            u2_k1 = 0.0
            u2_k2 = 0.0
            dot_v2_u1 = 0.0
            for i in range(ne):
                acc1 = 0.0
                for j in range(ne):
                    acc1 += Xinv_all[g, i, j] * v1[j]
                if i == k1:
                    u1_k1 = acc1
                elif i == k2:
                    u1_k2 = acc1
                dot_v2_u1 += v2[i] * acc1
                u2_k1 += Xinv_all[g, k1, i] * v2[i]
                u2_k2 += Xinv_all[g, k2, i] * v2[i]

            r = u1_k1 * u2_k2 - u1_k2 * u2_k1 - Xinv_all[g, k2, k1] * (dot_v2_u1 - x12)
            tot += weights[g] * r
        return tot

    # Exact fallback if any branch is singular on current configuration
    max_ld = -1e300
    for g in range(G):
        if abs(sign_all[g]) > 0.5 and logabs_all[g] > max_ld:
            max_ld = logabs_all[g]

    new_idx = idx.copy()
    new_idx[k1] = new_orb1
    new_idx[k2] = new_orb2
    tmpX = np.empty((ne, ne), dtype=np.float64)
    Z_new = 0.0
    for g in range(G):
        for a in range(ne):
            ia = new_idx[a]
            tmpX[a, a] = 0.0
            for b in range(a + 1, ne):
                val = X_sym[g, ia, new_idx[b]]
                tmpX[a, b] = val
                tmpX[b, a] = -val
        ns, nl = _pfaffian_slog(tmpX)
        if abs(ns) > 0.5:
            diff = nl - max_ld
            if diff > 500.0:
                diff = 500.0
            Z_new += chi_sym[g] * ns * math.exp(diff)
    return Z_new / Z_curr


# =============================================================================
# LOCAL ENERGY, LOG-DERIVATIVES, & OBSERVABLES KERNELS
# =============================================================================

@njit(cache=True)
def _pf_local_energy(idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
                     n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                     T_n: np.ndarray, T_s: np.ndarray,
                     X_sym: np.ndarray, Xinv_all: np.ndarray,
                     chi_sym: np.ndarray, logabs_all: np.ndarray,
                     sign_all: np.ndarray, weights: np.ndarray, Z_curr: float,
                     g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                     alpha_dh: np.ndarray, use_dh: bool,
                     nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                     nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                     th_p: np.ndarray, th_m: np.ndarray,
                     rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool,
                     hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
                     U: float) -> float:
    """Exact local energy E_loc(x) = <x|H|Psi>/<x|Psi> using lattice.hopping_csr_arrays."""
    N = len(n_up_occ)
    n_p = len(r_up)
    ratios_tmp = np.empty(X_sym.shape[0], dtype=np.float64)

    docc = 0.0
    for i in range(N):
        docc += n_up_occ[i] * n_dn_occ[i]
    e_loc = U * docc

    # Up-spin hops (slot k = a)
    for a in range(n_p):
        src = r_up[a]
        deg = hop_deg[src]
        for k_nb in range(deg):
            dst = hop_nbrs[src, k_nb]
            if n_up_occ[dst] == 0:
                r_pf = _pfaffian_ratio_rank1_all(
                    a, dst, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) > 1e-15:
                    dl = _single_hop_log_corr_ratio(
                        src, dst, 0, n_up_occ, n_dn_occ, T_n, T_s,
                        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                        th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                    )
                    e_loc += hop_amp[src, k_nb] * r_pf * math.exp(dl)

    # Down-spin hops (slot k = n_p + b, orbital = dst + N)
    for b in range(n_p):
        src = r_dn[b]
        deg = hop_deg[src]
        for k_nb in range(deg):
            dst = hop_nbrs[src, k_nb]
            if n_dn_occ[dst] == 0:
                r_pf = _pfaffian_ratio_rank1_all(
                    n_p + b, dst + N, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) > 1e-15:
                    dl = _single_hop_log_corr_ratio(
                        src, dst, 1, n_up_occ, n_dn_occ, T_n, T_s,
                        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                        th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                    )
                    e_loc += hop_amp[src, k_nb] * r_pf * math.exp(dl)

    return e_loc


@njit(cache=True)
def _pf_compute_O_row(r_up: np.ndarray, r_dn: np.ndarray,
                      n_up_occ: np.ndarray, n_dn_occ: np.ndarray, n_bar: float,
                      dist_class: np.ndarray, n_dist_classes: int,
                      use_jastrow: bool, use_spin_jastrow: bool, use_dh: bool,
                      nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                      nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                      opt_F: bool,
                      Xinv_all: np.ndarray, weights: np.ndarray,
                      branch_perm: np.ndarray, branch_c: np.ndarray, branch_s: np.ndarray,
                      F_tying_map: np.ndarray, F_tying_sign: np.ndarray, n_F_params: int,
                      O_out: np.ndarray):
    """
    Compute exact log-derivative vector O_k(x) = d ln Psi(x) / d theta_k
    for SU(2) + spatial projected Pfaffian wavefunction with optional signed sublattice tying.
    Parameter layout:
      [0]                    : g_gutz
      [+n_dist_classes]      : v_jastrow (if use_jastrow)
      [+n_dist_classes]      : vs_jastrow (if use_spin_jastrow)
      [+6]                   : alpha_dh (if use_dh)
      [+n_F_params]          : F_tied or raw F (if opt_F)
    """
    N = len(n_up_occ)
    n_p = len(r_up)
    O_out[:] = 0.0
    pos = 0

    # 1. Gutzwiller
    docc = 0.0
    for i in range(N):
        docc += n_up_occ[i] * n_dn_occ[i]
    O_out[pos] = -docc
    pos += 1

    # 2. Density Jastrow
    if use_jastrow:
        for i in range(N):
            dni = float(n_up_occ[i] + n_dn_occ[i]) - n_bar
            for j in range(i + 1, N):
                c = dist_class[i, j]
                if c >= 0:
                    dnj = float(n_up_occ[j] + n_dn_occ[j]) - n_bar
                    O_out[pos + c] -= dni * dnj
        pos += n_dist_classes

    # 3. Spin Jastrow
    if use_spin_jastrow:
        for i in range(N):
            si = float(n_up_occ[i] - n_dn_occ[i])
            for j in range(i + 1, N):
                c = dist_class[i, j]
                if c >= 0:
                    sj = float(n_up_occ[j] - n_dn_occ[j])
                    O_out[pos + c] -= si * sj
        pos += n_dist_classes

    # 4. Doublon-Holon
    if use_dh:
        feats = _compute_dh_features(n_up_occ, n_dn_occ, nn_nbrs, nn_deg, nnn_nbrs, nnn_deg)
        for k in range(6):
            O_out[pos + k] = feats[k]
        pos += 6

    # 5. Pairing amplitudes F (directly accumulated onto tied or raw parameters!)
    if opt_F:
        G = Xinv_all.shape[0]
        use_tying = (F_tying_map.shape[0] == N)
        u_perm = np.empty(n_p, dtype=np.int64)
        d_perm = np.empty(n_p, dtype=np.int64)

        for g in range(G):
            wg = weights[g]
            if abs(wg) < 1e-16:
                continue
            cb = branch_c[g]
            sb = branch_s[g]
            w_cs = wg * cb * sb
            w_c2 = wg * cb * cb
            w_s2 = wg * sb * sb

            for a in range(n_p):
                u_perm[a] = branch_perm[g, r_up[a]]
                d_perm[a] = branch_perm[g, r_dn[a]]

            if use_tying:
                # up-up and dn-dn blocks (only non-zero when c*s != 0)
                if abs(w_cs) > 1e-16:
                    for a in range(n_p):
                        ua = u_perm[a]
                        da = d_perm[a]
                        for b in range(n_p):
                            if a != b:
                                # up-up: +w_cs * Y[a, b] -> d/dF[ua, ub]
                                ub = u_perm[b]
                                oid = F_tying_map[ua, ub]
                                if oid >= 0:
                                    O_out[pos + oid] += F_tying_sign[ua, ub] * w_cs * Xinv_all[g, a, b]
                                # dn-dn: -w_cs * Y[np+a, np+b] -> d/dF[da, db]
                                db = d_perm[b]
                                oid2 = F_tying_map[da, db]
                                if oid2 >= 0:
                                    O_out[pos + oid2] -= F_tying_sign[da, db] * w_cs * Xinv_all[g, n_p + a, n_p + b]
                # up-dn block: Y[np+b, a] contributes w_c2 to F[ua, db] and w_s2 to F[db, ua]
                for a in range(n_p):
                    ua = u_perm[a]
                    for b in range(n_p):
                        db = d_perm[b]
                        yba = Xinv_all[g, n_p + b, a]
                        if abs(w_c2) > 1e-16:
                            oid = F_tying_map[ua, db]
                            if oid >= 0:
                                O_out[pos + oid] += F_tying_sign[ua, db] * w_c2 * yba
                        if abs(w_s2) > 1e-16:
                            oid2 = F_tying_map[db, ua]
                            if oid2 >= 0:
                                O_out[pos + oid2] += F_tying_sign[db, ua] * w_s2 * yba
            else:
                if abs(w_cs) > 1e-16:
                    for a in range(n_p):
                        ua = u_perm[a]
                        da = d_perm[a]
                        for b in range(n_p):
                            if a != b:
                                ub = u_perm[b]
                                db = d_perm[b]
                                O_out[pos + ua * N + ub] += w_cs * Xinv_all[g, a, b]
                                O_out[pos + da * N + db] -= w_cs * Xinv_all[g, n_p + a, n_p + b]
                for a in range(n_p):
                    ua = u_perm[a]
                    for b in range(n_p):
                        db = d_perm[b]
                        yba = Xinv_all[g, n_p + b, a]
                        if abs(w_c2) > 1e-16:
                            O_out[pos + ua * N + db] += w_c2 * yba
                        if abs(w_s2) > 1e-16:
                            O_out[pos + db * N + ua] += w_s2 * yba


@njit(cache=True)
def _pf_precompute_UQ(idx: np.ndarray, X_sym: np.ndarray, Xinv_all: np.ndarray,
                      N: int, U_tab: np.ndarray, Q_ud: np.ndarray):
    """
    Precompute O(G * 2N * Ne^2) tables ONCE per sample so every subsequent rank-2
    spin-exchange and bond-pairing Pfaffian ratio runs in O(G) (15x speedup!):
        U_tab[g, orb, i] = sum_j Xinv[g, i, j] * X_sym[g, orb, idx[j]]
        Q_ud[g, dn_s, up_s] = sum_i X_sym[g, dn_s + N, idx[i]] * U_tab[g, up_s, i]
    """
    G = X_sym.shape[0]
    ne = len(idx)
    n_orb = 2 * N
    for g in range(G):
        for o in range(n_orb):
            for i in range(ne):
                acc = 0.0
                for j in range(ne):
                    acc += Xinv_all[g, i, j] * X_sym[g, o, idx[j]]
                U_tab[g, o, i] = acc
        for ds in range(N):
            od = ds + N
            for us in range(N):
                acc = 0.0
                for i in range(ne):
                    acc += X_sym[g, od, idx[i]] * U_tab[g, us, i]
                Q_ud[g, ds, us] = acc


@njit(cache=True)
def _pfaffian_ratio_rank2_fast(k1: int, up_dst: int, k2: int, dn_dst: int,
                               idx: np.ndarray, X_sym: np.ndarray, Xinv_all: np.ndarray,
                               weights: np.ndarray, U_tab: np.ndarray, Q_ud: np.ndarray,
                               N: int) -> float:
    """O(G) exact rank-2 Pfaffian ratio using precomputed (U_tab, Q_ud) for non-singular states."""
    G = X_sym.shape[0]
    o1 = up_dst
    o2 = dn_dst + N
    ik1 = idx[k1]
    ik2 = idx[k2]
    tot = 0.0
    for g in range(G):
        wg = weights[g]
        if abs(wg) < 1e-16:
            continue
        x12 = X_sym[g, o1, o2]
        d1_k1 = -X_sym[g, o1, ik1]
        d1_k2 = x12 - X_sym[g, o1, ik2]
        d2_k1 = -x12 - X_sym[g, o2, ik1]
        d2_k2 = -X_sym[g, o2, ik2]
        y12 = Xinv_all[g, k1, k2]

        u10 = U_tab[g, o1, k1]
        u11 = U_tab[g, o1, k2]
        u20 = U_tab[g, o2, k1]
        u21 = U_tab[g, o2, k2]

        u1_k1 = u10 + y12 * d1_k2
        u1_k2 = u11 - y12 * d1_k1
        u2_k1 = u20 + y12 * d2_k2
        u2_k2 = u21 - y12 * d2_k1

        dot_v2_u1 = (
            Q_ud[g, dn_dst, up_dst]
            + d2_k1 * u10 + d2_k2 * u11
            - d1_k1 * u20 - d1_k2 * u21
            + y12 * (d2_k1 * d1_k2 - d2_k2 * d1_k1)
        )
        r = u1_k1 * u2_k2 - u1_k2 * u2_k1 + y12 * (dot_v2_u1 - x12)
        tot += wg * r
    return tot


@njit(cache=True)
def _pf_offdiag_spin_exchange(idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
                              n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                              T_n: np.ndarray, T_s: np.ndarray,
                              X_sym: np.ndarray, Xinv_all: np.ndarray,
                              chi_sym: np.ndarray, logabs_all: np.ndarray,
                              sign_all: np.ndarray, weights: np.ndarray, Z_curr: float,
                              g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                              alpha_dh: np.ndarray, use_dh: bool,
                              nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                              nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                              th_p: np.ndarray, th_m: np.ndarray,
                              rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool,
                              sxy_out: np.ndarray):
    """
    Compute exact off-diagonal 0.5 * (S+_i S-_j + S-_i S+_j) estimator matrix for current state.
    Uses O(G) precomputed (U_tab, Q_ud) rank-2 table when non-singular (15x faster).
    """
    N = len(n_up_occ)
    n_p = len(r_up)
    G = X_sym.shape[0]
    sxy_out[:, :] = 0.0

    has_sing = False
    for g in range(G):
        if abs(sign_all[g]) < 0.5:
            has_sing = True
            break

    if not has_sing:
        U_tab = np.empty((G, 2 * N, 2 * n_p), dtype=np.float64)
        Q_ud = np.empty((G, N, N), dtype=np.float64)
        _pf_precompute_UQ(idx, X_sym, Xinv_all, N, U_tab, Q_ud)
        for a in range(n_p):
            sj = r_up[a]
            if n_dn_occ[sj] == 1:
                continue
            for b in range(n_p):
                si = r_dn[b]
                if n_up_occ[si] == 1:
                    continue
                r_pf = _pfaffian_ratio_rank2_fast(
                    a, si, n_p + b, sj, idx, X_sym, Xinv_all, weights, U_tab, Q_ud, N
                )
                if abs(r_pf) > 1e-15:
                    dl = _two_hop_log_corr_ratio(
                        sj, si, si, sj, n_up_occ, n_dn_occ, T_n, T_s,
                        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                        th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                    )
                    val = -0.5 * r_pf * math.exp(dl)
                    sxy_out[si, sj] += val
                    sxy_out[sj, si] += val
        return

    for a in range(n_p):
        sj = r_up[a]
        if n_dn_occ[sj] == 1:
            continue
        for b in range(n_p):
            si = r_dn[b]
            if n_up_occ[si] == 1:
                continue
            r_pf = _pfaffian_ratio_rank2_all(
                a, si, n_p + b, sj + N, idx, X_sym, Xinv_all,
                chi_sym, logabs_all, sign_all, weights, Z_curr
            )
            if abs(r_pf) > 1e-15:
                dl = _two_hop_log_corr_ratio(
                    sj, si, si, sj, n_up_occ, n_dn_occ, T_n, T_s,
                    g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                    nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                    th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                )
                val = -0.5 * r_pf * math.exp(dl)
                sxy_out[si, sj] += val
                sxy_out[sj, si] += val


@njit(cache=True)
def _pf_bond_pairing_matrix(idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
                            n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                            up_pos: np.ndarray, dn_pos: np.ndarray,
                            T_n: np.ndarray, T_s: np.ndarray,
                            X_sym: np.ndarray, Xinv_all: np.ndarray,
                            chi_sym: np.ndarray, logabs_all: np.ndarray,
                            sign_all: np.ndarray, weights: np.ndarray, Z_curr: float,
                            g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                            alpha_dh: np.ndarray, use_dh: bool,
                            nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                            nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                            th_p: np.ndarray, th_m: np.ndarray,
                            rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool,
                            bond_a: np.ndarray, bond_b: np.ndarray,
                            phi_out: np.ndarray):
    """
    Compute exact singlet bond-bond pairing matrix Phi[u, v] = <Delta+_u Delta_v>
    for all NN bond pairs (u, v) using O(G) precomputed (U_tab, Q_ud) rank-2 table (15x faster!).
    """
    N = len(n_up_occ)
    n_p = len(r_up)
    G = X_sym.shape[0]
    n_bonds = len(bond_a)
    ratios_tmp = np.empty(G, dtype=np.float64)
    phi_out[:, :] = 0.0

    has_sing = False
    for g in range(G):
        if abs(sign_all[g]) < 0.5:
            has_sing = True
            break

    U_tab = np.empty((G, 2 * N, 2 * n_p), dtype=np.float64)
    Q_ud = np.empty((G, N, N), dtype=np.float64)
    if not has_sing:
        _pf_precompute_UQ(idx, X_sym, Xinv_all, N, U_tab, Q_ud)

    for u in range(n_bonds):
        i = bond_a[u]
        ip = bond_b[u]
        u_opt0 = (n_up_occ[i] == 1 and n_dn_occ[ip] == 1)
        u_opt1 = (n_up_occ[ip] == 1 and n_dn_occ[i] == 1)
        if not (u_opt0 or u_opt1):
            continue

        for v in range(n_bonds):
            j = bond_a[v]
            jp = bond_b[v]
            acc = 0.0

            for m_u in range(2):
                if m_u == 0:
                    if not u_opt0:
                        continue
                    p = i
                    q = ip
                else:
                    if not u_opt1:
                        continue
                    p = ip
                    q = i

                a_slot = up_pos[p]
                b_slot = dn_pos[q]

                for m_v in range(2):
                    if m_v == 0:
                        r = j
                        s = jp
                    else:
                        r = jp
                        s = j

                    if (r != p and n_up_occ[r] == 1) or (s != q and n_dn_occ[s] == 1):
                        continue

                    if r == p and s == q:
                        acc += 1.0
                    elif r == p:
                        if not has_sing:
                            # Exact O(G) rank-1 from U_tab: r_g = -U_tab[g, s+N, n_p+b_slot]
                            r_pf = 0.0
                            for g in range(G):
                                r_pf -= weights[g] * U_tab[g, s + N, n_p + b_slot]
                        else:
                            r_pf = _pfaffian_ratio_rank1_all(
                                n_p + b_slot, s + N, idx, X_sym, Xinv_all, chi_sym,
                                logabs_all, sign_all, weights, Z_curr, ratios_tmp
                            )
                        if abs(r_pf) > 1e-15:
                            dl = _single_hop_log_corr_ratio(
                                q, s, 1, n_up_occ, n_dn_occ, T_n, T_s,
                                g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                                nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                                th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                            )
                            acc += r_pf * math.exp(dl)
                    elif s == q:
                        if not has_sing:
                            r_pf = 0.0
                            for g in range(G):
                                r_pf -= weights[g] * U_tab[g, r, a_slot]
                        else:
                            r_pf = _pfaffian_ratio_rank1_all(
                                a_slot, r, idx, X_sym, Xinv_all, chi_sym,
                                logabs_all, sign_all, weights, Z_curr, ratios_tmp
                            )
                        if abs(r_pf) > 1e-15:
                            dl = _single_hop_log_corr_ratio(
                                p, r, 0, n_up_occ, n_dn_occ, T_n, T_s,
                                g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                                nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                                th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                            )
                            acc += r_pf * math.exp(dl)
                    else:
                        if not has_sing:
                            r_pf = _pfaffian_ratio_rank2_fast(
                                a_slot, r, n_p + b_slot, s, idx, X_sym, Xinv_all,
                                weights, U_tab, Q_ud, N
                            )
                        else:
                            r_pf = _pfaffian_ratio_rank2_all(
                                a_slot, r, n_p + b_slot, s + N, idx, X_sym, Xinv_all,
                                chi_sym, logabs_all, sign_all, weights, Z_curr
                            )
                        if abs(r_pf) > 1e-15:
                            dl = _two_hop_log_corr_ratio(
                                p, r, q, s, n_up_occ, n_dn_occ, T_n, T_s,
                                g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                                nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                                th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                            )
                            acc += r_pf * math.exp(dl)

            phi_out[u, v] = 0.5 * acc


# =============================================================================
# SINGLE-CHAIN NOGIL MCMC KERNELS (SR SAMPLING, OBSERVABLES, & 1-STEP LANCZOS)
# =============================================================================

@njit(cache=True)
def _pf_mcmc_sweep(r_up: np.ndarray, r_dn: np.ndarray, idx: np.ndarray,
                   n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                   T_n: np.ndarray, T_s: np.ndarray,
                   X_sym: np.ndarray, X_all: np.ndarray, Xinv_all: np.ndarray,
                   chi_sym: np.ndarray, logabs_all: np.ndarray,
                   sign_all: np.ndarray, weights: np.ndarray, Z_curr: float,
                   g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                   alpha_dh: np.ndarray, use_dh: bool,
                   nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                   nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                   th_p: np.ndarray, th_m: np.ndarray,
                   rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool,
                   n_steps: int, rng_state: np.ndarray) -> float:
    """Perform `n_steps` single-hop + spin-exchange Metropolis moves; returns updated Z_curr."""
    N = len(n_up_occ)
    n_p = len(r_up)
    G = X_sym.shape[0]
    ratios_tmp = np.empty(G, dtype=np.float64)

    for _ in range(n_steps):
        u_move = _rng_uniform(rng_state)
        if u_move < 0.88:
            # Single-electron hop (60% NN, 28% arbitrary site for global ergodicity)
            spin = 0 if _rng_uniform(rng_state) < 0.5 else 1
            if spin == 0:
                a = int(_rng_randint(rng_state, n_p))
                src = r_up[a]
                if u_move < 0.60 and nn_deg[src] > 0:
                    dst = nn_nbrs[src, int(_rng_randint(rng_state, nn_deg[src]))]
                else:
                    dst = int(_rng_randint(rng_state, N))
                if n_up_occ[dst] == 1:
                    continue
                r_pf = _pfaffian_ratio_rank1_all(
                    a, dst, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) < 1e-15:
                    continue
                dl = _single_hop_log_corr_ratio(
                    src, dst, 0, n_up_occ, n_dn_occ, T_n, T_s,
                    g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                    nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                    th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                )
                ratio = r_pf * math.exp(dl)
                if ratio * ratio >= 1.0 or _rng_uniform(rng_state) < ratio * ratio:
                    _pfaffian_update_rank1_all(
                        a, dst, idx, X_sym, X_all, Xinv_all, logabs_all, sign_all, ratios_tmp
                    )
                    r_up[a] = dst
                    n_up_occ[src] = 0
                    n_up_occ[dst] = 1
                    for j in range(N):
                        T_n[j] += v_mat[j, dst] - v_mat[j, src]
                        T_s[j] += vs_mat[j, dst] - vs_mat[j, src]
                    Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
            else:
                b = int(_rng_randint(rng_state, n_p))
                src = r_dn[b]
                if u_move < 0.55 and nn_deg[src] > 0:
                    dst = nn_nbrs[src, int(_rng_randint(rng_state, nn_deg[src]))]
                else:
                    dst = int(_rng_randint(rng_state, N))
                if n_dn_occ[dst] == 1:
                    continue
                r_pf = _pfaffian_ratio_rank1_all(
                    n_p + b, dst + N, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) < 1e-15:
                    continue
                dl = _single_hop_log_corr_ratio(
                    src, dst, 1, n_up_occ, n_dn_occ, T_n, T_s,
                    g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                    nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                    th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                )
                ratio = r_pf * math.exp(dl)
                if ratio * ratio >= 1.0 or _rng_uniform(rng_state) < ratio * ratio:
                    _pfaffian_update_rank1_all(
                        n_p + b, dst + N, idx, X_sym, X_all, Xinv_all, logabs_all, sign_all, ratios_tmp
                    )
                    r_dn[b] = dst
                    n_dn_occ[src] = 0
                    n_dn_occ[dst] = 1
                    for j in range(N):
                        T_n[j] += v_mat[j, dst] - v_mat[j, src]
                        T_s[j] -= vs_mat[j, dst] - vs_mat[j, src]
                    Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
        else:
            # Spin-exchange move between two opposite-spin singly-occupied sites
            a = int(_rng_randint(rng_state, n_p))
            b = int(_rng_randint(rng_state, n_p))
            su = r_up[a]
            sd = r_dn[b]
            if n_dn_occ[su] == 1 or n_up_occ[sd] == 1:
                continue
            r_pf = _pfaffian_ratio_rank2_all(
                a, sd, n_p + b, su + N, idx, X_sym, Xinv_all,
                chi_sym, logabs_all, sign_all, weights, Z_curr
            )
            if abs(r_pf) < 1e-15:
                continue
            dl = _two_hop_log_corr_ratio(
                su, sd, sd, su, n_up_occ, n_dn_occ, T_n, T_s,
                g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
            )
            ratio = r_pf * math.exp(dl)
            if ratio * ratio >= 1.0 or _rng_uniform(rng_state) < ratio * ratio:
                # Fast O(G * N_e^2) sequential 2x rank-1 inverse update (replaces O(G * N_e^3) full rebuild!)
                _pfaffian_ratio_rank1_all(
                    a, sd, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                _pfaffian_update_rank1_all(
                    a, sd, idx, X_sym, X_all, Xinv_all, logabs_all, sign_all, ratios_tmp
                )
                _pfaffian_ratio_rank1_all(
                    n_p + b, su + N, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                _pfaffian_update_rank1_all(
                    n_p + b, su + N, idx, X_sym, X_all, Xinv_all, logabs_all, sign_all, ratios_tmp
                )
                r_up[a] = sd
                r_dn[b] = su
                n_up_occ[su] = 0
                n_up_occ[sd] = 1
                n_dn_occ[sd] = 0
                n_dn_occ[su] = 1
                for j in range(N):
                    T_s[j] += 2.0 * (vs_mat[j, sd] - vs_mat[j, su])
                Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

    return Z_curr


@njit(cache=True)
def _pf_init_chain_state(r_up: np.ndarray, r_dn: np.ndarray, N: int, n_bar: float,
                         v_mat: np.ndarray, vs_mat: np.ndarray,
                         X_sym: np.ndarray, chi_sym: np.ndarray,
                         rng_state: np.ndarray):
    """Initialize walker arrays and guarantee strictly non-nodal start (|Z| > 1e-10)."""
    n_p = len(r_up)
    G = X_sym.shape[0]
    idx = np.empty(2 * n_p, dtype=np.int64)
    n_up_occ = np.zeros(N, dtype=np.int64)
    n_dn_occ = np.zeros(N, dtype=np.int64)
    T_n = np.zeros(N, dtype=np.float64)
    T_s = np.zeros(N, dtype=np.float64)
    X_all = np.empty((G, 2 * n_p, 2 * n_p), dtype=np.float64)
    Xinv_all = np.empty((G, 2 * n_p, 2 * n_p), dtype=np.float64)
    logabs_all = np.empty(G, dtype=np.float64)
    sign_all = np.empty(G, dtype=np.float64)
    weights = np.empty(G, dtype=np.float64)

    for attempt in range(200):
        for a in range(n_p):
            idx[a] = r_up[a]
            idx[n_p + a] = r_dn[a] + N
        _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
        Z = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
        if abs(Z) > 1e-10:
            break
        # Random non-overlapping redraw
        perm = np.arange(N, dtype=np.int64)
        for i in range(N - 1, 0, -1):
            j = int(_rng_randint(rng_state, i + 1))
            tmp = perm[i]
            perm[i] = perm[j]
            perm[j] = tmp
        for a in range(n_p):
            r_up[a] = perm[a]
        for i in range(N - 1, 0, -1):
            j = int(_rng_randint(rng_state, i + 1))
            tmp = perm[i]
            perm[i] = perm[j]
            perm[j] = tmp
        for b in range(n_p):
            r_dn[b] = perm[b]

    n_up_occ[:] = 0
    n_dn_occ[:] = 0
    for a in range(n_p):
        n_up_occ[r_up[a]] = 1
        n_dn_occ[r_dn[a]] = 1
    for i in range(N):
        acc_n = 0.0
        acc_s = 0.0
        for j in range(N):
            acc_n += v_mat[i, j] * (float(n_up_occ[j] + n_dn_occ[j]) - n_bar)
            acc_s += vs_mat[i, j] * float(n_up_occ[j] - n_dn_occ[j])
        T_n[i] = acc_n
        T_s[i] = acc_s

    return idx, n_up_occ, n_dn_occ, T_n, T_s, X_all, Xinv_all, logabs_all, sign_all, weights, Z


@njit(nogil=True, cache=True)
def _pf_sample_sr_one_chain(r_up_init: np.ndarray, r_dn_init: np.ndarray,
                            N: int, n_bar: float,
                            X_sym: np.ndarray, chi_sym: np.ndarray,
                            branch_perm: np.ndarray, branch_c: np.ndarray, branch_s: np.ndarray,
                            g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                            alpha_dh: np.ndarray, use_dh: bool,
                            use_jastrow: bool, use_spin_jastrow: bool, opt_F: bool,
                            dist_class: np.ndarray, n_dist_classes: int,
                            nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                            nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                            F_tying_map: np.ndarray, F_tying_sign: np.ndarray, n_F_params: int,
                            hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
                            U: float,
                            burn_in_sweeps: int, n_samples: int, thin_steps: int,
                            seed: uint64, n_params: int,
                            E_out: np.ndarray, O_out: np.ndarray,
                            r_up_end: np.ndarray, r_dn_end: np.ndarray):
    rng_state = np.array([seed if seed != uint64(0) else uint64(88172645463325252)], dtype=np.uint64)
    r_up = r_up_init.copy()
    r_dn = r_dn_init.copy()
    n_p = len(r_up)
    empty1 = np.empty(0, dtype=np.float64)
    empty2 = np.empty((0, 0), dtype=np.float64)

    (idx, n_up_occ, n_dn_occ, T_n, T_s,
     X_all, Xinv_all, logabs_all, sign_all, weights, Z_curr) = _pf_init_chain_state(
        r_up, r_dn, N, n_bar, v_mat, vs_mat, X_sym, chi_sym, rng_state
    )

    sweep_steps = max(2 * n_p, 8)
    for sw in range(burn_in_sweeps):
        Z_curr = _pf_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            empty1, empty1, empty2, empty2, False, sweep_steps, rng_state
        )
        if sw % 4 == 3:
            _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
            Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

    for s in range(n_samples):
        Z_curr = _pf_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            empty1, empty1, empty2, empty2, False, thin_steps, rng_state
        )
        if s % 10 == 0:
            _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
            Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

        E_out[s] = _pf_local_energy(
            idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            empty1, empty1, empty2, empty2, False, hop_nbrs, hop_amp, hop_deg, U
        )
        _pf_compute_O_row(
            r_up, r_dn, n_up_occ, n_dn_occ, n_bar,
            dist_class, n_dist_classes, use_jastrow, use_spin_jastrow, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg, opt_F,
            Xinv_all, weights, branch_perm, branch_c, branch_s,
            F_tying_map, F_tying_sign, n_F_params, O_out[s]
        )

    r_up_end[:] = r_up
    r_dn_end[:] = r_dn


@njit(nogil=True, cache=True)
def _pf_measure_obs_one_chain(r_up_init: np.ndarray, r_dn_init: np.ndarray,
                              N: int, n_bar: float,
                              X_sym: np.ndarray, chi_sym: np.ndarray,
                              g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                              alpha_dh: np.ndarray, use_dh: bool,
                              nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                              nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                              bond_a: np.ndarray, bond_b: np.ndarray,
                              hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
                              U: float,
                              burn_in_sweeps: int, n_samples: int, thin_steps: int,
                              compute_pairing: bool, seed: uint64,
                              E_out: np.ndarray, docc_out: np.ndarray,
                              n_site_acc: np.ndarray, sz_site_acc: np.ndarray,
                              nn_acc: np.ndarray, szsz_acc: np.ndarray,
                              sxy_acc: np.ndarray, phi_acc: np.ndarray,
                              r_up_end: np.ndarray, r_dn_end: np.ndarray):
    rng_state = np.array([seed if seed != uint64(0) else uint64(88172645463325252)], dtype=np.uint64)
    r_up = r_up_init.copy()
    r_dn = r_dn_init.copy()
    n_p = len(r_up)
    n_bonds = len(bond_a)
    empty1 = np.empty(0, dtype=np.float64)
    empty2 = np.empty((0, 0), dtype=np.float64)

    (idx, n_up_occ, n_dn_occ, T_n, T_s,
     X_all, Xinv_all, logabs_all, sign_all, weights, Z_curr) = _pf_init_chain_state(
        r_up, r_dn, N, n_bar, v_mat, vs_mat, X_sym, chi_sym, rng_state
    )

    sweep_steps = max(2 * n_p, 8)
    for sw in range(burn_in_sweeps):
        Z_curr = _pf_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            empty1, empty1, empty2, empty2, False, sweep_steps, rng_state
        )
        if sw % 4 == 3:
            _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
            Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

    sxy_tmp = np.empty((N, N), dtype=np.float64)
    phi_tmp = np.empty((n_bonds, n_bonds), dtype=np.float64)
    up_pos = np.full(N, -1, dtype=np.int64)
    dn_pos = np.full(N, -1, dtype=np.int64)

    n_site_acc[:] = 0.0
    sz_site_acc[:] = 0.0
    nn_acc[:, :] = 0.0
    szsz_acc[:, :] = 0.0
    sxy_acc[:, :] = 0.0
    if compute_pairing:
        phi_acc[:, :] = 0.0

    for s in range(n_samples):
        Z_curr = _pf_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            empty1, empty1, empty2, empty2, False, thin_steps, rng_state
        )
        if s % 4 == 0:
            _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
            Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

        E_out[s] = _pf_local_energy(
            idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            empty1, empty1, empty2, empty2, False, hop_nbrs, hop_amp, hop_deg, U
        )

        d_cnt = 0.0
        for i in range(N):
            nu = n_up_occ[i]
            nd = n_dn_occ[i]
            ni = float(nu + nd)
            szi = 0.5 * float(nu - nd)
            di = float(nu * nd)
            d_cnt += di
            n_site_acc[i] += ni
            sz_site_acc[i] += szi
            sxy_acc[i, i] += 0.5 * (ni - 2.0 * di)
            for j in range(N):
                nj = float(n_up_occ[j] + n_dn_occ[j])
                szj = 0.5 * float(n_up_occ[j] - n_dn_occ[j])
                nn_acc[i, j] += ni * nj
                szsz_acc[i, j] += szi * szj
        docc_out[s] = d_cnt / float(N)

        _pf_offdiag_spin_exchange(
            idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            empty1, empty1, empty2, empty2, False, sxy_tmp
        )
        for i in range(N):
            for j in range(N):
                sxy_acc[i, j] += sxy_tmp[i, j]

        if compute_pairing:
            up_pos[:] = -1
            dn_pos[:] = -1
            for a in range(n_p):
                up_pos[r_up[a]] = a
                dn_pos[r_dn[a]] = a
            _pf_bond_pairing_matrix(
                idx, r_up, r_dn, n_up_occ, n_dn_occ, up_pos, dn_pos, T_n, T_s,
                X_sym, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
                g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                empty1, empty1, empty2, empty2, False,
                bond_a, bond_b, phi_tmp
            )
            for u in range(n_bonds):
                for v in range(n_bonds):
                    phi_acc[u, v] += phi_tmp[u, v]

    inv_ns = 1.0 / float(n_samples)
    n_site_acc[:] *= inv_ns
    sz_site_acc[:] *= inv_ns
    nn_acc[:, :] *= inv_ns
    szsz_acc[:, :] *= inv_ns
    sxy_acc[:, :] *= inv_ns
    if compute_pairing:
        phi_acc[:, :] *= inv_ns

    r_up_end[:] = r_up
    r_dn_end[:] = r_dn


@njit(cache=True)
def _pf_local_H_and_H2(idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
                       n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                       T_n: np.ndarray, T_s: np.ndarray,
                       X_sym: np.ndarray, X_all: np.ndarray, Xinv_all: np.ndarray,
                       chi_sym: np.ndarray, logabs_all: np.ndarray,
                       sign_all: np.ndarray, weights: np.ndarray, Z_curr: float,
                       g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                       alpha_dh: np.ndarray, use_dh: bool,
                       nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                       nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                       hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
                       U: float):
    """
    Compute exact pair (E_loc(x), (H^2)_loc(x)) for 1-step variational Lanczos:
        (H^2)_loc(x) = sum_{x'} H_{x, x'} E_loc(x') Psi(x') / Psi(x).
    """
    N = len(n_up_occ)
    n_p = len(r_up)
    G = X_sym.shape[0]
    empty1 = np.empty(0, dtype=np.float64)
    empty2 = np.empty((0, 0), dtype=np.float64)

    docc = 0.0
    for i in range(N):
        docc += n_up_occ[i] * n_dn_occ[i]
    e_diag = U * docc

    e_loc = e_diag
    h2_off = 0.0

    idx_p = idx.copy()
    r_up_p = r_up.copy()
    r_dn_p = r_dn.copy()
    n_up_p = n_up_occ.copy()
    n_dn_p = n_dn_occ.copy()
    T_n_p = T_n.copy()
    T_s_p = T_s.copy()
    X_all_p = np.empty_like(X_all)
    Xinv_all_p = np.empty_like(Xinv_all)
    logabs_p = np.empty_like(logabs_all)
    sign_p = np.empty_like(sign_all)
    weights_p = np.empty_like(weights)
    ratios_tmp = np.empty(G, dtype=np.float64)

    for spin in range(2):
        for p_idx in range(n_p):
            src = r_up[p_idx] if spin == 0 else r_dn[p_idx]
            slot = p_idx if spin == 0 else n_p + p_idx
            deg = hop_deg[src]

            for k_nb in range(deg):
                dst = hop_nbrs[src, k_nb]
                occ_dst = n_up_occ[dst] if spin == 0 else n_dn_occ[dst]
                if occ_dst == 1:
                    continue

                new_orb = dst if spin == 0 else dst + N
                r_pf = _pfaffian_ratio_rank1_all(
                    slot, new_orb, idx, X_sym, Xinv_all, chi_sym,
                    logabs_all, sign_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) < 1e-15:
                    continue

                dl = _single_hop_log_corr_ratio(
                    src, dst, spin, n_up_occ, n_dn_occ, T_n, T_s,
                    g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                    nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                    empty1, empty1, empty2, empty2, False
                )
                ratio = r_pf * math.exp(dl)
                contrib = hop_amp[src, k_nb] * ratio
                e_loc += contrib

                idx_p[:] = idx
                X_all_p[:, :, :] = X_all
                Xinv_all_p[:, :, :] = Xinv_all
                logabs_p[:] = logabs_all
                sign_p[:] = sign_all
                _pfaffian_update_rank1_all(
                    slot, new_orb, idx_p, X_sym, X_all_p, Xinv_all_p,
                    logabs_p, sign_p, ratios_tmp
                )
                Z_p = _compute_branch_weights(chi_sym, logabs_p, sign_p, weights_p)
                if abs(Z_p) < 1e-14:
                    continue

                if spin == 0:
                    r_up_p[p_idx] = dst
                    n_up_p[src] = 0
                    n_up_p[dst] = 1
                    for j in range(N):
                        T_n_p[j] = T_n[j] + v_mat[j, dst] - v_mat[j, src]
                        T_s_p[j] = T_s[j] + vs_mat[j, dst] - vs_mat[j, src]
                else:
                    r_dn_p[p_idx] = dst
                    n_dn_p[src] = 0
                    n_dn_p[dst] = 1
                    for j in range(N):
                        T_n_p[j] = T_n[j] + v_mat[j, dst] - v_mat[j, src]
                        T_s_p[j] = T_s[j] - (vs_mat[j, dst] - vs_mat[j, src])

                e_prime = _pf_local_energy(
                    idx_p, r_up_p, r_dn_p, n_up_p, n_dn_p, T_n_p, T_s_p,
                    X_sym, Xinv_all_p, chi_sym, logabs_p, sign_p, weights_p, Z_p,
                    g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                    nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                    empty1, empty1, empty2, empty2, False, hop_nbrs, hop_amp, hop_deg, U
                )
                h2_off += contrib * e_prime

                if spin == 0:
                    r_up_p[p_idx] = src
                    n_up_p[src] = 1
                    n_up_p[dst] = 0
                else:
                    r_dn_p[p_idx] = src
                    n_dn_p[src] = 1
                    n_dn_p[dst] = 0

    h2_loc = e_diag * e_loc + h2_off
    return e_loc, h2_loc


@njit(nogil=True, cache=True)
def _pf_lanczos_1step_one_chain(r_up_init: np.ndarray, r_dn_init: np.ndarray,
                                N: int, n_bar: float,
                                X_sym: np.ndarray, chi_sym: np.ndarray,
                                g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                                alpha_dh: np.ndarray, use_dh: bool,
                                nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                                nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                                hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
                                U: float,
                                burn_in_sweeps: int, n_samples: int, thin_steps: int,
                                seed: uint64,
                                E_out: np.ndarray, H2_out: np.ndarray,
                                r_up_end: np.ndarray, r_dn_end: np.ndarray):
    rng_state = np.array([seed if seed != uint64(0) else uint64(88172645463325252)], dtype=np.uint64)
    r_up = r_up_init.copy()
    r_dn = r_dn_init.copy()
    n_p = len(r_up)
    empty1 = np.empty(0, dtype=np.float64)
    empty2 = np.empty((0, 0), dtype=np.float64)

    (idx, n_up_occ, n_dn_occ, T_n, T_s,
     X_all, Xinv_all, logabs_all, sign_all, weights, Z_curr) = _pf_init_chain_state(
        r_up, r_dn, N, n_bar, v_mat, vs_mat, X_sym, chi_sym, rng_state
    )

    sweep_steps = max(2 * n_p, 8)
    for sw in range(burn_in_sweeps):
        Z_curr = _pf_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            empty1, empty1, empty2, empty2, False, sweep_steps, rng_state
        )
        if sw % 4 == 3:
            _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
            Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

    for s in range(n_samples):
        Z_curr = _pf_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            empty1, empty1, empty2, empty2, False, thin_steps, rng_state
        )
        _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
        Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

        el, h2l = _pf_local_H_and_H2(
            idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg, hop_nbrs, hop_amp, hop_deg, U
        )
        E_out[s] = el
        H2_out[s] = h2l

    r_up_end[:] = r_up
    r_dn_end[:] = r_dn


# =============================================================================
# HIGH-LEVEL PFAFFIAN HUBBARD VMC SOLVER CLASS
# =============================================================================

class PfaffianHubbardVMC:
    """
    Exact SU(2) Spin-Singlet (S=0) + Spatial Momentum Pfaffian mVMC + SR + 1-Step Lanczos.
    """

    def __init__(
        self,
        lattice: Lattice,
        n_up: int,
        n_dn: int,
        t: float = 1.0,
        tp: float = 0.0,
        U: float = 8.0,
        n_beta: int = 4,
        spatial_perms: list | None = None,
        use_jastrow: bool = True,
        use_spin_jastrow: bool = False,
        use_dh: bool = True,
        opt_F: bool = True,
        F_tying_map: np.ndarray | None = None,
        F_tying_sign: np.ndarray | None = None,
        seed: int = 42,
    ):
        assert n_up == n_dn, "SU(2) S=0 singlet Pfaffian requires N_up == N_dn"
        self.lattice = lattice
        self.N = lattice.n_sites
        self.n_up = n_up
        self.n_dn = n_dn
        self.n_p = n_up
        self.n_bar = float(n_up + n_dn) / float(self.N)
        self.t = float(t)
        self.tp = float(tp)
        self.U = float(U)
        self.n_beta = int(n_beta)

        self.use_jastrow = use_jastrow
        self.use_spin_jastrow = use_spin_jastrow
        self.use_dh = use_dh
        self.opt_F = opt_F
        self.rng = np.random.default_rng(seed)

        # Build spatial symmetry list: each entry (perm_array, chi)
        if spatial_perms is None:
            self.spatial_perms = [(np.arange(self.N, dtype=np.int64), 1.0)]
        else:
            self.spatial_perms = [(np.asarray(p, dtype=np.int64), float(c)) for p, c in spatial_perms]

        # Gauss-Legendre nodes on u = cos(beta) in [-1, 1]
        u_pts, w_pts = np.polynomial.legendre.leggauss(self.n_beta)
        self.betas = np.arccos(u_pts)
        self.gl_weights = 0.5 * w_pts  # sum(gl_weights) == 1.0

        self.n_sym = len(self.spatial_perms) * self.n_beta
        self.chi_sym = np.empty(self.n_sym, dtype=np.float64)
        self.branch_perm = np.empty((self.n_sym, self.N), dtype=np.int64)
        self.branch_c = np.empty(self.n_sym, dtype=np.float64)
        self.branch_s = np.empty(self.n_sym, dtype=np.float64)

        g = 0
        for perm, chi_sp in self.spatial_perms:
            for b in range(self.n_beta):
                self.chi_sym[g] = chi_sp * self.gl_weights[b]
                self.branch_perm[g] = perm
                self.branch_c[g] = math.cos(0.5 * self.betas[b])
                self.branch_s[g] = math.sin(0.5 * self.betas[b])
                g += 1

        # Lattice neighbor, hopping, & bond tables
        self.dist_class = lattice.jastrow_class
        self.n_dist_classes = lattice.n_jastrow_classes
        self.nn_nbrs = lattice.nn_nbrs
        self.nn_deg = lattice.nn_deg
        self.nnn_nbrs = lattice.nnn_nbrs
        self.nnn_deg = lattice.nnn_deg
        self.hop_nbrs, self.hop_amp, self.hop_deg = lattice.hopping_csr_arrays(t=self.t, tp=self.tp)
        self.bond_a = np.array([a for a, _, _ in lattice.nn_bonds], dtype=np.int64)
        self.bond_b = np.array([b for _, b, _ in lattice.nn_bonds], dtype=np.int64)

        # Signed sublattice tying
        if F_tying_map is not None:
            self.F_tying_map = np.asarray(F_tying_map, dtype=np.int64)
            assert self.F_tying_map.shape == (self.N, self.N)
            if F_tying_sign is not None:
                self.F_tying_sign = np.asarray(F_tying_sign, dtype=np.float64)
            else:
                self.F_tying_sign = np.where(self.F_tying_map >= 0, 1.0, 0.0).astype(np.float64)
            self.n_F_params = int(self.F_tying_map.max()) + 1
        else:
            self.F_tying_map = np.empty((0, 0), dtype=np.int64)
            self.F_tying_sign = np.empty((0, 0), dtype=np.float64)
            self.n_F_params = self.N * self.N

        # Variational parameters
        self.g_gutz = 0.8
        self.v_jastrow = np.zeros(self.n_dist_classes, dtype=np.float64)
        self.vs_jastrow = np.zeros(self.n_dist_classes, dtype=np.float64)
        self.alpha_dh = np.zeros(6, dtype=np.float64)
        self.F = np.eye(self.N, dtype=np.float64) + 0.05 * self.rng.standard_normal((self.N, self.N))
        self.F_tied = np.zeros(self.n_F_params, dtype=np.float64)
        self._sync_F_from_raw(self.F)

        # Persistent MCMC walkers
        self.walkers_up = None
        self.walkers_dn = None

    @property
    def n_params(self) -> int:
        p = 1  # g_gutz
        if self.use_jastrow:
            p += self.n_dist_classes
        if self.use_spin_jastrow:
            p += self.n_dist_classes
        if self.use_dh:
            p += 6
        if self.opt_F:
            p += self.n_F_params
        return p

    def _sync_F_from_raw(self, F_raw: np.ndarray):
        """Project an N x N matrix F_raw onto the signed tying orbits (if active) and store."""
        F_raw = np.asarray(F_raw, dtype=np.float64).copy()
        if self.F_tying_map.shape[0] == self.N:
            sums = np.zeros(self.n_F_params, dtype=np.float64)
            cnts = np.zeros(self.n_F_params, dtype=np.float64)
            for i in range(self.N):
                for j in range(self.N):
                    oid = self.F_tying_map[i, j]
                    if oid >= 0:
                        sums[oid] += self.F_tying_sign[i, j] * F_raw[i, j]
                        cnts[oid] += 1.0
            self.F_tied = sums / np.maximum(cnts, 1.0)
            self._unpack_F_tied()
        else:
            self.F = F_raw
            self.F_tied = F_raw.ravel().copy()

    def _unpack_F_tied(self):
        if self.F_tying_map.shape[0] == self.N:
            F_new = np.zeros((self.N, self.N), dtype=np.float64)
            mask = self.F_tying_map >= 0
            F_new[mask] = self.F_tying_sign[mask] * self.F_tied[self.F_tying_map[mask]]
            self.F = F_new
        else:
            self.F = self.F_tied.reshape(self.N, self.N)

    def set_F(self, F_init: np.ndarray):
        self._sync_F_from_raw(F_init)

    def get_params(self) -> np.ndarray:
        parts = [np.array([self.g_gutz], dtype=np.float64)]
        if self.use_jastrow:
            parts.append(self.v_jastrow.copy())
        if self.use_spin_jastrow:
            parts.append(self.vs_jastrow.copy())
        if self.use_dh:
            parts.append(self.alpha_dh.copy())
        if self.opt_F:
            parts.append(self.F_tied.copy())
        return np.concatenate(parts)

    def set_params(self, theta: np.ndarray):
        pos = 0
        self.g_gutz = float(theta[pos])
        pos += 1
        if self.use_jastrow:
            self.v_jastrow = theta[pos:pos + self.n_dist_classes].copy()
            pos += self.n_dist_classes
        if self.use_spin_jastrow:
            self.vs_jastrow = theta[pos:pos + self.n_dist_classes].copy()
            pos += self.n_dist_classes
        if self.use_dh:
            self.alpha_dh = theta[pos:pos + 6].copy()
            pos += 6
        if self.opt_F:
            self.F_tied = theta[pos:pos + self.n_F_params].copy()
            self._unpack_F_tied()
            pos += self.n_F_params

    def _build_jastrow_matrices(self):
        v_mat = np.zeros((self.N, self.N), dtype=np.float64)
        vs_mat = np.zeros((self.N, self.N), dtype=np.float64)
        dc = self.dist_class
        mask = dc >= 0
        if self.use_jastrow:
            v_mat[mask] = self.v_jastrow[dc[mask]]
        if self.use_spin_jastrow:
            vs_mat[mask] = self.vs_jastrow[dc[mask]]
        return v_mat, vs_mat

    def _build_X_sym(self) -> np.ndarray:
        """Build (G, 2N, 2N) real skew-symmetric pair matrices for all SU(2) x spatial branches."""
        N = self.N
        X_sym = np.zeros((self.n_sym, 2 * N, 2 * N), dtype=np.float64)
        for g in range(self.n_sym):
            p = self.branch_perm[g]
            Fs = self.F[np.ix_(p, p)]
            FA = 0.5 * (Fs - Fs.T)
            c = self.branch_c[g]
            s = self.branch_s[g]
            ud = (c * c) * Fs + (s * s) * Fs.T
            X_sym[g, :N, :N] = (-2.0 * c * s) * FA
            X_sym[g, N:, N:] = (+2.0 * c * s) * FA
            X_sym[g, :N, N:] = ud
            X_sym[g, N:, :N] = -ud.T
        return X_sym

    def _ensure_walkers(self, n_chains: int):
        if self.walkers_up is None or self.walkers_up.shape[0] != n_chains:
            self.walkers_up = np.empty((n_chains, self.n_p), dtype=np.int64)
            self.walkers_dn = np.empty((n_chains, self.n_p), dtype=np.int64)
            for c in range(n_chains):
                perm = self.rng.permutation(self.N)
                self.walkers_up[c] = perm[:self.n_p]
                perm2 = self.rng.permutation(self.N)
                self.walkers_dn[c] = perm2[:self.n_p]

    def evaluate_psi(self, r_up: np.ndarray, r_dn: np.ndarray) -> float:
        """Exact scalar amplitude Psi(r_up, r_dn) (used for ED verification & unit tests)."""
        X_sym = self._build_X_sym()
        v_mat, vs_mat = self._build_jastrow_matrices()
        N = self.N
        n_up_occ = np.zeros(N, dtype=np.int64)
        n_dn_occ = np.zeros(N, dtype=np.int64)
        n_up_occ[r_up] = 1
        n_dn_occ[r_dn] = 1
        empty1 = np.empty(0, dtype=np.float64)
        empty2 = np.empty((0, 0), dtype=np.float64)
        lc = _compute_log_corr_full(
            n_up_occ, n_dn_occ, self.n_bar, self.g_gutz, v_mat, vs_mat,
            self.alpha_dh, self.use_dh, self.nn_nbrs, self.nn_deg,
            self.nnn_nbrs, self.nnn_deg, empty1, empty2, empty2, False
        )
        idx = np.concatenate([r_up, r_dn + N]).astype(np.int64)
        pf_sum = 0.0
        for g in range(self.n_sym):
            sub = X_sym[g][np.ix_(idx, idx)]
            s, lp = _pfaffian_slog(sub)
            if abs(s) > 0.5:
                pf_sum += self.chi_sym[g] * s * math.exp(lp)
        return pf_sum * math.exp(lc)

    def sample_sr(self, n_chains: int = 16, n_samples_per_chain: int = 100,
                  burn_in_sweeps: int = 6, thin_factor: float = 1.0):
        """Run parallel MCMC chains returning (E_samples, O_matrix)."""
        self._ensure_walkers(n_chains)
        X_sym = self._build_X_sym()
        v_mat, vs_mat = self._build_jastrow_matrices()
        P = self.n_params
        thin_steps = max(int(round(thin_factor * 2 * self.n_p)), 8)

        E_chains = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        O_chains = np.empty((n_chains, n_samples_per_chain, P), dtype=np.float64)
        up_end = np.empty_like(self.walkers_up)
        dn_end = np.empty_like(self.walkers_dn)
        seeds = self.rng.integers(1, (1 << 62) - 1, size=n_chains, dtype=np.uint64)

        def _run(c):
            _pf_sample_sr_one_chain(
                self.walkers_up[c], self.walkers_dn[c], self.N, self.n_bar,
                X_sym, self.chi_sym, self.branch_perm, self.branch_c, self.branch_s,
                self.g_gutz, v_mat, vs_mat, self.alpha_dh, self.use_dh,
                self.use_jastrow, self.use_spin_jastrow, self.opt_F,
                self.dist_class, self.n_dist_classes,
                self.nn_nbrs, self.nn_deg, self.nnn_nbrs, self.nnn_deg,
                self.F_tying_map, self.F_tying_sign, self.n_F_params,
                self.hop_nbrs, self.hop_amp, self.hop_deg, self.U,
                burn_in_sweeps, n_samples_per_chain, thin_steps,
                seeds[c], P, E_chains[c], O_chains[c], up_end[c], dn_end[c]
            )

        if not _pf_sample_sr_one_chain.signatures:
            _run(0)
            futs = [_EXECUTOR.submit(_run, c) for c in range(1, n_chains)]
        else:
            futs = [_EXECUTOR.submit(_run, c) for c in range(n_chains)]
        for f in futs:
            f.result()

        self.walkers_up = up_end
        self.walkers_dn = dn_end
        return E_chains, O_chains

    def sr_step(
        self,
        n_chains: int = 16,
        n_samples_per_chain: int = 120,
        burn_in_sweeps: int = 5,
        thin_factor: float = 1.0,
        lr: float = 0.08,
        diag_shift: float = 1e-2,
        max_fs_norm: float = 0.08,
        max_param_step: float = 0.15,
    ) -> dict:
        """Execute one Stochastic Reconfiguration (Natural Gradient) update step."""
        t0 = time.perf_counter()
        E_chains, O_chains = self.sample_sr(
            n_chains=n_chains, n_samples_per_chain=n_samples_per_chain,
            burn_in_sweeps=burn_in_sweeps, thin_factor=thin_factor
        )
        E_all = E_chains.ravel()
        O_all = O_chains.reshape(-1, self.n_params)
        N_s = len(E_all)
        P = self.n_params

        # Robust outlier clipping (>12 MAD) to prevent rare nodal spikes from destabilizing SR
        e_med = float(np.median(E_all))
        mad = float(np.median(np.abs(E_all - e_med))) + 1e-6
        valid = np.abs(E_all - e_med) <= 18.0 * mad
        if valid.sum() < int(0.9 * N_s):
            valid = np.ones(N_s, dtype=np.bool_)

        Ev = E_all[valid]
        Ov = O_all[valid]
        Nv = len(Ev)

        E_mean = float(np.mean(Ev))
        chain_means = np.mean(E_chains, axis=1)
        E_err = float(np.std(chain_means, ddof=1) / math.sqrt(n_chains))
        E_var = float(np.var(Ev))

        dE = Ev - E_mean
        O_mean = np.mean(Ov, axis=0)
        dO = Ov - O_mean[None, :]
        # Force vector f_k = -(<E O_k> - <E><O_k>)
        f_vec = -(dO.T @ dE) / float(Nv)

        # Solve (S + diag_shift * I) delta = f_vec
        if P <= 350:
            S = (dO.T @ dO) / float(Nv)
            S_reg = S.copy()
            diag_s = np.diag(S)
            S_reg[np.diag_indices(P)] += diag_shift + 1e-4 * np.maximum(diag_s, 1.0)
            try:
                cf = cho_factor(S_reg)
                delta = cho_solve(cf, f_vec)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(S_reg, f_vec, rcond=1e-6)[0]
            fs_sq = float(delta @ (S @ delta))
        else:
            # Matrix-free Jacobi-preconditioned CG
            diag_s = np.mean(dO * dO, axis=0)
            reg_vec = diag_shift + 1e-4 * np.maximum(diag_s, 1.0)
            inv_pre = 1.0 / (diag_s + reg_vec)

            def matvec(x):
                return (dO.T @ (dO @ x)) / float(Nv) + reg_vec * x

            x = np.zeros(P, dtype=np.float64)
            r = f_vec.copy()
            z = inv_pre * r
            p = z.copy()
            rz_old = float(r @ z)
            for _ in range(80):
                if rz_old < 1e-12:
                    break
                Ap = matvec(p)
                denom = float(p @ Ap) + 1e-18
                alpha = rz_old / denom
                x += alpha * p
                r -= alpha * Ap
                z = inv_pre * r
                rz_new = float(r @ z)
                if math.sqrt(rz_new) < 1e-6:
                    break
                p = z + (rz_new / rz_old) * p
                rz_old = rz_new
            delta = x
            tmp = dO @ delta
            fs_sq = float(tmp @ tmp) / float(Nv)

        # Fubini-Study trust-region step scaling
        step = lr * delta
        fs_norm = lr * math.sqrt(max(fs_sq, 0.0))
        if fs_norm > max_fs_norm and fs_norm > 1e-12:
            step *= max_fs_norm / fs_norm
        max_abs = float(np.max(np.abs(step)))
        if max_abs > max_param_step and max_abs > 1e-12:
            step *= max_param_step / max_abs

        theta_new = self.get_params() + step
        # Keep g_gutz reasonable
        theta_new[0] = float(np.clip(theta_new[0], -1.0, 5.0))
        self.set_params(theta_new)

        # Normalize F to unit RMS every step to lock gauge scale cleanly for Polyak averaging
        if self.opt_F:
            f_rms = float(np.sqrt(np.mean(self.F * self.F)))
            if f_rms > 1e-12:
                self.F /= f_rms
                self.F_tied /= f_rms

        elapsed = time.perf_counter() - t0
        return {
            "E_total": E_mean,
            "E_per_site": E_mean / self.N,
            "E_err": E_err / self.N,
            "E_var_per_site": E_var / self.N,
            "fs_norm": fs_norm,
            "max_step": float(np.max(np.abs(step))),
            "elapsed": elapsed,
        }

    def optimize(
        self,
        n_steps: int = 100,
        n_chains: int = 16,
        n_samples_per_chain: int = 120,
        burn_in_sweeps: int = 4,
        lr_start: float = 0.08,
        lr_end: float = 0.025,
        diag_start: float = 2e-2,
        diag_end: float = 3e-3,
        max_fs_norm: float = 0.08,
        print_every: int = 10,
        avg_last: int = 15,
    ) -> list:
        """Run annealed SR optimization with Polyak tail parameter averaging."""
        history = []
        tail_thetas = []
        for step in range(n_steps):
            frac = step / max(n_steps - 1, 1)
            lr = lr_start * ((lr_end / lr_start) ** frac)
            diag = diag_start * ((diag_end / diag_start) ** frac)
            info = self.sr_step(
                n_chains=n_chains,
                n_samples_per_chain=n_samples_per_chain,
                burn_in_sweeps=burn_in_sweeps if step > 0 else max(burn_in_sweeps, 15),
                lr=lr,
                diag_shift=diag,
                max_fs_norm=max_fs_norm,
            )
            history.append(info)
            if step >= n_steps - avg_last:
                tail_thetas.append(self.get_params())
            if print_every > 0 and (step % print_every == 0 or step == n_steps - 1):
                print(
                    f"  step {step:3d}/{n_steps} | E/N = {info['E_per_site']:.6f} +/- {info['E_err']:.6f} "
                    f"| var/N = {info['E_var_per_site']:.4f} | fs = {info['fs_norm']:.4f} | {info['elapsed']:.2f}s",
                    flush=True,
                )

        if len(tail_thetas) > 0:
            # Align F sign with final step before Polyak averaging (Pfaffian is invariant under F -> -F for even N_p)
            ref = tail_thetas[-1]
            aligned = []
            for th in tail_thetas:
                th_c = th.copy()
                if self.opt_F and float(np.dot(th_c[-self.n_F_params:], ref[-self.n_F_params:])) < 0.0:
                    th_c[-self.n_F_params:] *= -1.0
                aligned.append(th_c)
            self.set_params(np.mean(aligned, axis=0))
        return history

    def measure_observables(
        self,
        n_chains: int = 16,
        n_samples_per_chain: int = 200,
        burn_in_sweeps: int = 15,
        thin_factor: float = 1.2,
        compute_pairing: bool = True,
    ) -> dict:
        """High-statistics measurement of E/N, D/N, <S^2>, S(q), N(q), and d-wave P_d(r)."""
        self._ensure_walkers(n_chains)
        X_sym = self._build_X_sym()
        v_mat, vs_mat = self._build_jastrow_matrices()
        N = self.N
        n_bonds = len(self.bond_a)
        thin_steps = max(int(round(thin_factor * 2 * self.n_p)), 10)

        E_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        D_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        n_site_c = np.empty((n_chains, N), dtype=np.float64)
        sz_site_c = np.empty((n_chains, N), dtype=np.float64)
        nn_c = np.empty((n_chains, N, N), dtype=np.float64)
        szsz_c = np.empty((n_chains, N, N), dtype=np.float64)
        sxy_c = np.empty((n_chains, N, N), dtype=np.float64)
        phi_c = np.empty((n_chains, n_bonds, n_bonds), dtype=np.float64)
        up_end = np.empty_like(self.walkers_up)
        dn_end = np.empty_like(self.walkers_dn)
        seeds = self.rng.integers(1, (1 << 62) - 1, size=n_chains, dtype=np.uint64)

        def _run(c):
            _pf_measure_obs_one_chain(
                self.walkers_up[c], self.walkers_dn[c], N, self.n_bar,
                X_sym, self.chi_sym, self.g_gutz, v_mat, vs_mat,
                self.alpha_dh, self.use_dh,
                self.nn_nbrs, self.nn_deg, self.nnn_nbrs, self.nnn_deg,
                self.bond_a, self.bond_b, self.hop_nbrs, self.hop_amp, self.hop_deg, self.U,
                burn_in_sweeps, n_samples_per_chain, thin_steps,
                compute_pairing, seeds[c],
                E_c[c], D_c[c], n_site_c[c], sz_site_c[c],
                nn_c[c], szsz_c[c], sxy_c[c], phi_c[c], up_end[c], dn_end[c]
            )

        if not _pf_measure_obs_one_chain.signatures:
            _run(0)
            futs = [_EXECUTOR.submit(_run, c) for c in range(1, n_chains)]
        else:
            futs = [_EXECUTOR.submit(_run, c) for c in range(n_chains)]
        for f in futs:
            f.result()

        self.walkers_up = up_end
        self.walkers_dn = dn_end

        E_chain_means = np.mean(E_c, axis=1)
        D_chain_means = np.mean(D_c, axis=1)
        E_tot = float(np.mean(E_chain_means))
        E_tot_err = float(np.std(E_chain_means, ddof=1) / math.sqrt(n_chains))
        D_mean = float(np.mean(D_chain_means))
        D_err = float(np.std(D_chain_means, ddof=1) / math.sqrt(n_chains))

        n_site = np.mean(n_site_c, axis=0)
        sz_site = np.mean(sz_site_c, axis=0)
        nn_corr = np.mean(nn_c, axis=0)
        ss_c = szsz_c + sxy_c
        ss_corr = np.mean(ss_c, axis=0)

        # Total spin <S^2> with chain error bar
        S2_chains = np.sum(ss_c, axis=(1, 2))
        S2_mean = float(np.mean(S2_chains))
        S2_err = float(np.std(S2_chains, ddof=1) / math.sqrt(n_chains))

        # Structure factors S(q) and N(q) with chain error bars
        qx_vals, qy_vals = self.lattice.momentum_grid()
        rx = self.lattice.coords[:, 0]
        ry = self.lattice.coords[:, 1]
        S_q_c = np.empty((n_chains, len(qx_vals), len(qy_vals)), dtype=np.float64)
        N_q_c = np.empty((n_chains, len(qx_vals), len(qy_vals)), dtype=np.float64)

        for c in range(n_chains):
            dn_dn = (
                nn_c[c]
                - self.n_bar * (n_site_c[c][:, None] + n_site_c[c][None, :])
                + self.n_bar * self.n_bar
            )
            for ix, qx in enumerate(qx_vals):
                for iy, qy in enumerate(qy_vals):
                    ph = np.exp(1j * (qx * rx + qy * ry))
                    S_q_c[c, ix, iy] = np.real(ph.conj() @ ss_c[c] @ ph) / N
                    N_q_c[c, ix, iy] = np.real(ph.conj() @ dn_dn @ ph) / N

        res = {
            "E_total": E_tot,
            "E_total_err": E_tot_err,
            "E_per_site": E_tot / N,
            "E_per_site_err": E_tot_err / N,
            "E_kin_per_site": E_tot / N - self.U * D_mean,
            "E_pot_per_site": self.U * D_mean,
            "E_var_per_site": float(np.var(E_c)) / N,
            "double_occ": D_mean,
            "double_occ_err": D_err,
            "S_total_sq": S2_mean,
            "S_total_sq_err": S2_err,
            "n_site": n_site.tolist(),
            "sz_site": sz_site.tolist(),
            "ss_corr": ss_corr.tolist(),
            "S_q": np.mean(S_q_c, axis=0).tolist(),
            "S_q_err": (np.std(S_q_c, axis=0, ddof=1) / math.sqrt(n_chains)).tolist(),
            "N_q": np.mean(N_q_c, axis=0).tolist(),
            "N_q_err": (np.std(N_q_c, axis=0, ddof=1) / math.sqrt(n_chains)).tolist(),
        }

        if compute_pairing:
            res.update(self._postprocess_pairing(phi_c))

        return res

    def _postprocess_pairing(self, phi_c: np.ndarray) -> dict:
        """Convert per-chain Phi_bond matrices into P_d(r), Phi_xx(r), Phi_yy(r), Phi_xy(r)."""
        n_chains = phi_c.shape[0]
        N = self.N
        bond_idx = {}
        for idx, (a, b, _) in enumerate(self.lattice.nn_bonds):
            bond_idx[(a, b)] = idx
            bond_idx[(b, a)] = idx
        x_bonds = [(bond_idx[(a, b)], a) for a, b, _ in self.lattice.x_bonds]
        y_bonds = [(bond_idx[(a, b)], a) for a, b, _ in self.lattice.y_bonds]

        # Site-centered P_d matrix per chain
        P_d_c = np.zeros((n_chains, N, N), dtype=np.float64)
        for i in range(N):
            nbrs_i = self.lattice.site_dwave[i]
            for j in range(N):
                nbrs_j = self.lattice.site_dwave[j]
                acc = np.zeros(n_chains, dtype=np.float64)
                for ni, si in nbrs_i:
                    bi = bond_idx[(i, ni)]
                    for nj, sj in nbrs_j:
                        bj = bond_idx[(j, nj)]
                        acc += (si * sj) * phi_c[:, bi, bj]
                P_d_c[:, i, j] = 0.25 * acc

        dist_pairs = {}
        for i in range(N):
            for j in range(N):
                r = str(round(math.sqrt(self.lattice.dist_sq[i, j]), 6))
                dist_pairs.setdefault(r, []).append((i, j))

        P_d_by_r = {}
        P_d_err_by_r = {}
        for r, pairs in sorted(dist_pairs.items(), key=lambda x: float(x[0])):
            vals = np.mean([P_d_c[:, i, j] for i, j in pairs], axis=0)
            P_d_by_r[r] = float(np.mean(vals))
            P_d_err_by_r[r] = float(np.std(vals, ddof=1) / math.sqrt(n_chains))

        def avg_orient(list_a, list_b):
            dp = {}
            for ia, sa in list_a:
                for ib, sb in list_b:
                    r = str(round(math.sqrt(self.lattice.dist_sq[sa, sb]), 6))
                    dp.setdefault(r, []).append((ia, ib))
            m_dict, e_dict = {}, {}
            for r, pairs in sorted(dp.items(), key=lambda x: float(x[0])):
                vals = np.mean([phi_c[:, ia, ib] for ia, ib in pairs], axis=0)
                m_dict[r] = float(np.mean(vals))
                e_dict[r] = float(np.std(vals, ddof=1) / math.sqrt(n_chains))
            return m_dict, e_dict

        pxx, pxx_e = avg_orient(x_bonds, x_bonds)
        pyy, pyy_e = avg_orient(y_bonds, y_bonds)
        pxy, pxy_e = avg_orient(x_bonds, y_bonds)
        return {
            "P_d_by_r": P_d_by_r,
            "P_d_err_by_r": P_d_err_by_r,
            "Phi_xx_by_r": pxx,
            "Phi_xx_err_by_r": pxx_e,
            "Phi_yy_by_r": pyy,
            "Phi_yy_err_by_r": pyy_e,
            "Phi_xy_by_r": pxy,
            "Phi_xy_err_by_r": pxy_e,
        }

    def compute_lanczos_1step(
        self,
        n_chains: int = 16,
        n_samples_per_chain: int = 180,
        burn_in_sweeps: int = 15,
        thin_factor: float = 1.1,
    ) -> dict:
        """
        Exact strictly variational 1-step Lanczos |Psi_1(alpha)> = (1 + alpha H)|Psi_0>
        directly on top of the SU(2) + K=(0,0) Pfaffian state, with block-jackknife
        error bars, independent Hermitian mu2 check, and Sorella-Imada zero-variance extrapolation.
        """
        t0 = time.perf_counter()
        self._ensure_walkers(n_chains)
        X_sym = self._build_X_sym()
        v_mat, vs_mat = self._build_jastrow_matrices()
        N = self.N
        thin_steps = max(int(round(thin_factor * 2 * self.n_p)), 10)

        E_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        H2_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        up_end = np.empty_like(self.walkers_up)
        dn_end = np.empty_like(self.walkers_dn)
        seeds = self.rng.integers(1, (1 << 62) - 1, size=n_chains, dtype=np.uint64)

        def _run(c):
            _pf_lanczos_1step_one_chain(
                self.walkers_up[c], self.walkers_dn[c], N, self.n_bar,
                X_sym, self.chi_sym, self.g_gutz, v_mat, vs_mat,
                self.alpha_dh, self.use_dh,
                self.nn_nbrs, self.nn_deg, self.nnn_nbrs, self.nnn_deg,
                self.hop_nbrs, self.hop_amp, self.hop_deg, self.U,
                burn_in_sweeps, n_samples_per_chain, thin_steps,
                seeds[c], E_c[c], H2_c[c], up_end[c], dn_end[c]
            )

        if not _pf_lanczos_1step_one_chain.signatures:
            _run(0)
            futs = [_EXECUTOR.submit(_run, c) for c in range(1, n_chains)]
        else:
            futs = [_EXECUTOR.submit(_run, c) for c in range(n_chains)]
        for f in futs:
            f.result()

        self.walkers_up = up_end
        self.walkers_dn = dn_end

        def _solve_from_moments(e_arr, h2_arr):
            h1 = float(np.mean(e_arr))
            h2 = float(np.mean(e_arr * e_arr))
            h3 = float(np.mean(e_arr * h2_arr))
            h4 = float(np.mean(h2_arr * h2_arr))

            # Centered moments
            mu2 = max(h2 - h1 * h1, 1e-12)
            mu3 = h3 - 3.0 * h1 * h2 + 2.0 * (h1 ** 3)
            mu4 = h4 - 4.0 * h1 * h3 + 6.0 * (h1 ** 2) * h2 - 3.0 * (h1 ** 4)

            # Optimal alpha minimizing E(alpha) = (h1 + 2 a h2 + a^2 h3) / (1 + 2 a h1 + a^2 h2)
            # In centered basis |psi_1> = |0> + c |1> with |1> = (H - h1)|0> / sqrt(mu2):
            # H_eff = [[h1, sqrt(mu2)], [sqrt(mu2), h1 + mu3/mu2]]
            d_diag = mu3 / mu2
            disc = math.sqrt(d_diag * d_diag + 4.0 * mu2)
            e1 = h1 + 0.5 * (d_diag - disc)
            # Corresponding alpha = c / sqrt(mu2)
            # Eigenvalue eq: (e1 - h1) = alpha * mu2  => alpha = (e1 - h1) / mu2 (wait: exact!)
            # Check: (H - h1)(1 + a(H - h1)) => e1 - h1 = a * mu2 / (1 + a^2 mu2)?
            # In centered basis: |psi> = |0> + gamma*(H - h1)|0>,
            # E(gamma) - h1 = (2 gamma mu2 + gamma^2 mu3) / (1 + gamma^2 mu2)
            gamma = (e1 - h1) / mu2  # exact solution of quadratic!
            denom = 1.0 + gamma * gamma * mu2
            # Variance of |psi_1>: <(H - e1)^2>
            # <(H - h1)^2 (1 + g(H-h1))^2> / denom = (mu2 + 2 g mu3 + g^2 mu4) / denom
            m2_1 = (mu2 + 2.0 * gamma * mu3 + gamma * gamma * mu4) / denom
            var1 = max(m2_1 - (e1 - h1) ** 2, 1e-12)

            if mu2 > var1 + 1e-8:
                e_ext = e1 - (var1 / (mu2 - var1)) * (h1 - e1)
            else:
                e_ext = e1
            return h1 / N, mu2 / N, e1 / N, var1 / N, e_ext / N, gamma

        e0_full, v0_full, e1_full, v1_full, ext_full, gamma_full = _solve_from_moments(E_c.ravel(), H2_c.ravel())

        # Block jackknife across n_chains
        jk_e0 = np.empty(n_chains)
        jk_v0 = np.empty(n_chains)
        jk_e1 = np.empty(n_chains)
        jk_v1 = np.empty(n_chains)
        jk_ext = np.empty(n_chains)
        for c in range(n_chains):
            mask = np.ones(n_chains, dtype=np.bool_)
            mask[c] = False
            jk_e0[c], jk_v0[c], jk_e1[c], jk_v1[c], jk_ext[c], _ = _solve_from_moments(
                E_c[mask].ravel(), H2_c[mask].ravel()
            )

        def _jk_err(arr):
            return float(math.sqrt((n_chains - 1.0) / n_chains * np.sum((arr - np.mean(arr)) ** 2)))

        mu2_diffs = np.mean(E_c * E_c, axis=1) - np.mean(H2_c, axis=1)
        mu2_chk = float(abs(np.mean(mu2_diffs)))
        mu2_chk_err = float(np.std(mu2_diffs, ddof=1) / math.sqrt(n_chains))

        return {
            "E0_per_site": e0_full,
            "E0_err": _jk_err(jk_e0),
            "var0_per_site": v0_full,
            "var0_err": _jk_err(jk_v0),
            "E_L1_per_site": e1_full,
            "E_L1_err": _jk_err(jk_e1),
            "var1_per_site": v1_full,
            "var1_err": _jk_err(jk_v1),
            "E_extrap_per_site": ext_full,
            "E_extrap_err": _jk_err(jk_ext),
            "alpha_opt": gamma_full,
            "mu2_self_check_diff": mu2_chk,
            "mu2_self_check_err": mu2_chk_err,
            "elapsed": time.perf_counter() - t0,
            "n_samples_total": n_chains * n_samples_per_chain,
        }

    def save_checkpoint(self, path: str):
        np.savez(
            path,
            g_gutz=self.g_gutz,
            v_jastrow=self.v_jastrow,
            vs_jastrow=self.vs_jastrow,
            alpha_dh=self.alpha_dh,
            F=self.F,
            F_tied=self.F_tied,
            n_beta=self.n_beta,
            t=self.t,
            tp=self.tp,
            U=self.U,
        )

    def load_checkpoint(self, path: str):
        data = np.load(path, allow_pickle=True)
        self.g_gutz = float(data["g_gutz"])
        if self.use_jastrow and "v_jastrow" in data and len(data["v_jastrow"]) == self.n_dist_classes:
            self.v_jastrow = data["v_jastrow"].copy()
        if self.use_spin_jastrow and "vs_jastrow" in data and len(data["vs_jastrow"]) == self.n_dist_classes:
            self.vs_jastrow = data["vs_jastrow"].copy()
        if self.use_dh and "alpha_dh" in data:
            self.alpha_dh = data["alpha_dh"].copy()
        self._sync_F_from_raw(data["F"])
