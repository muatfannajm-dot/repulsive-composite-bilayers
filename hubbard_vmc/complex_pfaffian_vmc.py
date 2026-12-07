"""
Phase 4 Step 3: Exact Complex-Twist (complex128) SU(2) Spin-Singlet Pfaffian mVMC Engine
with Holomorphic Stochastic Reconfiguration (SR) & Layer-Asymmetric Heterobilayer Support.

Capabilities:
  1. True complex128 pairing matrix F in C^{N x N} with exact Gauss-Legendre SU(2)
     spin-singlet (S=0) projection (X^{(g)} complex skew-symmetric: X^T = -X).
  2. Pure-Numba nogil complex128 Parlett-Reid Pfaffian, complex LU inverse, O(N_e) rank-1
     Pfaffian ratio, O(N_e^2) skew-symmetric inverse update, and rank-2 spin/pairing ratios.
  3. Arbitrary complex Peierls hopping matrix T_complex[i, j] = T[i, j] * exp(i * A0 * g_b):
     - Uniform Peierls flux twist Phi_x -> exact charge-2e flux-quantization curve E(Phi_x)!
     - Transverse Meissner magnetic field A(y) = A0 cos(q_y y) x_hat -> TRUE NON-PERTURBATIVE
       FULLY RELAXED VARIATIONAL MEISSNER SUPERFLUID STIFFNESS on 32 & 48 sites:
           D_s^Meissner / pi = 2 * [E_0(A0) - E_0(0)] / (N_w * A0^2) !
  4. Native Layer-Asymmetric Heterobilayer physics: per-layer (t_z, tp_z, U_z, V_z, eps_z),
     independent per-layer Gutzwiller parameters (g_L0, g_L1), variational layer fugacity h_L1,
     charge Jastrow, and asymmetric sublattice tying (`make_heterobilayer_2sub_tying`).
  5. Layer-resolved observables: E/N (Re & Im Hermiticity check), n_L0/n_L1, docc_L0/docc_L1,
     <S^2>, rung <S_0 . S_1>, P_d0(r), proximity-induced P_d1(r), P_d01(r), and P_perp(r).
"""

import math
import time
import numpy as np
from numba import njit, uint64
from scipy.linalg import cho_factor, cho_solve

from vmc import _EXECUTOR, _rng_uniform, _rng_randint
from stiffness_ed import _sinc_rad
from stiffness_vmc import BilayerLatticeVMC


# =============================================================================
# LOW-LEVEL COMPLEX128 PFAFFIAN & SKEW-SYMMETRIC LINEAR ALGEBRA KERNELS (NOGIL)
# =============================================================================

@njit(cache=True)
def _c_lu_inv(A: np.ndarray, Ainv: np.ndarray) -> bool:
    """
    Pure-Numba Gauss-Jordan / LU inverse for complex128 n x n matrix A (nogil safe).
    Returns True if invertible, False if singular.
    """
    n = A.shape[0]
    M = A.copy()
    Ainv[:, :] = 0.0 + 0.0j
    for i in range(n):
        Ainv[i, i] = 1.0 + 0.0j

    for k in range(n):
        piv_row = k
        max_v = abs(M[k, k])
        for i in range(k + 1, n):
            v = abs(M[i, k])
            if v > max_v:
                max_v = v
                piv_row = i
        if max_v < 1e-14:
            Ainv[:, :] = 0.0 + 0.0j
            return False
        if piv_row != k:
            for j in range(k, n):
                tmp = M[k, j]
                M[k, j] = M[piv_row, j]
                M[piv_row, j] = tmp
            for j in range(n):
                tmp = Ainv[k, j]
                Ainv[k, j] = Ainv[piv_row, j]
                Ainv[piv_row, j] = tmp
        inv_p = 1.0 / M[k, k]
        for j in range(k, n):
            M[k, j] *= inv_p
        for j in range(n):
            Ainv[k, j] *= inv_p
        for i in range(n):
            if i != k:
                fac = M[i, k]
                if abs(fac) > 1e-16:
                    for j in range(k, n):
                        M[i, j] -= fac * M[k, j]
                    for j in range(n):
                        Ainv[i, j] -= fac * Ainv[k, j]
    return True


@njit(cache=True)
def _c_pfaffian_slog(X: np.ndarray):
    """
    Pure-Numba Parlett-Reid algorithm with partial pivoting for a complex128 2n x 2n
    skew-symmetric matrix X (X^T = -X, NO conjugate!).
    Returns (unit_phase: complex128, log_abs_pf: float64). Returns (0j, -1e300) if singular.
    """
    n = X.shape[0]
    M = X.copy()
    phase = 1.0 + 0.0j
    logabs = 0.0

    for k in range(0, n, 2):
        kp = k + 1
        max_val = abs(M[k + 1, k])
        for j in range(k + 2, n):
            v = abs(M[j, k])
            if v > max_val:
                max_val = v
                kp = j
        if max_val < 1e-14:
            return 0.0 + 0.0j, -1e300

        if kp != k + 1:
            phase = -phase
            for j in range(k, n):
                tmp = M[k + 1, j]
                M[k + 1, j] = M[kp, j]
                M[kp, j] = tmp
            for i in range(k, n):
                tmp = M[i, k + 1]
                M[i, k + 1] = M[i, kp]
                M[i, kp] = tmp

        piv = M[k, k + 1]
        apiv = abs(piv)
        if apiv < 1e-14:
            return 0.0 + 0.0j, -1e300
        phase *= piv / apiv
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

    return phase, logabs


@njit(cache=True)
def _c_pfaffian_slog_and_inv(X: np.ndarray, Xinv: np.ndarray):
    phase, logabs = _c_pfaffian_slog(X)
    if abs(phase) < 0.5:
        Xinv[:, :] = 0.0 + 0.0j
        return 0.0 + 0.0j, -1e300
    ok = _c_lu_inv(X, Xinv)
    if not ok:
        Xinv[:, :] = 0.0 + 0.0j
        return 0.0 + 0.0j, -1e300
    # Enforce exact complex skew-symmetry Xinv^T = -Xinv (NO conjugate!)
    n = X.shape[0]
    for i in range(n):
        Xinv[i, i] = 0.0 + 0.0j
        for j in range(i + 1, n):
            v = 0.5 * (Xinv[i, j] - Xinv[j, i])
            Xinv[i, j] = v
            Xinv[j, i] = -v
    return phase, logabs


@njit(cache=True)
def _c_compute_branch_weights(chi_sym: np.ndarray, logabs_all: np.ndarray,
                              phase_all: np.ndarray, weights_out: np.ndarray) -> complex:
    G = len(chi_sym)
    max_ld = -1e300
    for g in range(G):
        if abs(phase_all[g]) > 0.5 and logabs_all[g] > max_ld:
            max_ld = logabs_all[g]
    if max_ld < -1e200:
        weights_out[:] = 0.0 + 0.0j
        return 0.0 + 0.0j
    Z = 0.0 + 0.0j
    for g in range(G):
        if abs(phase_all[g]) > 0.5:
            d = logabs_all[g] - max_ld
            w = chi_sym[g] * phase_all[g] * math.exp(d) if d > -700.0 else 0.0 + 0.0j
            weights_out[g] = w
            Z += w
        else:
            weights_out[g] = 0.0 + 0.0j
    if abs(Z) > 1e-300:
        inv_Z = 1.0 / Z
        for g in range(G):
            weights_out[g] *= inv_Z
    return Z


@njit(cache=True)
def _c_build_X_and_inv_all(X_sym: np.ndarray, idx: np.ndarray,
                           X_all: np.ndarray, Xinv_all: np.ndarray,
                           logabs_all: np.ndarray, phase_all: np.ndarray):
    G = X_sym.shape[0]
    ne = len(idx)
    for g in range(G):
        for a in range(ne):
            ia = idx[a]
            X_all[g, a, a] = 0.0 + 0.0j
            for b in range(a + 1, ne):
                v = X_sym[g, ia, idx[b]]
                X_all[g, a, b] = v
                X_all[g, b, a] = -v
        ph, lp = _c_pfaffian_slog_and_inv(X_all[g], Xinv_all[g])
        phase_all[g] = ph
        logabs_all[g] = lp


@njit(cache=True)
def _c_pfaffian_ratio_rank1_all(k: int, new_orb: int, idx: np.ndarray,
                                X_sym: np.ndarray, Xinv_all: np.ndarray,
                                chi_sym: np.ndarray, logabs_all: np.ndarray,
                                phase_all: np.ndarray, weights: np.ndarray,
                                Z_curr: complex, ratios_out: np.ndarray) -> complex:
    G = X_sym.shape[0]
    ne = len(idx)
    has_sing = False
    for g in range(G):
        if abs(phase_all[g]) < 0.5:
            has_sing = True
            break

    if not has_sing:
        tot = 0.0 + 0.0j
        for g in range(G):
            acc = 0.0 + 0.0j
            for j in range(ne):
                if j != k:
                    acc += Xinv_all[g, k, j] * X_sym[g, new_orb, idx[j]]
            r = -acc
            ratios_out[g] = r
            tot += weights[g] * r
        return tot

    max_ld = -1e300
    for g in range(G):
        if abs(phase_all[g]) > 0.5 and logabs_all[g] > max_ld:
            max_ld = logabs_all[g]
    new_idx = idx.copy()
    new_idx[k] = new_orb
    tmpX = np.empty((ne, ne), dtype=np.complex128)
    new_phases = np.empty(G, dtype=np.complex128)
    new_logs = np.empty(G, dtype=np.float64)
    for g in range(G):
        if abs(phase_all[g]) > 0.5:
            acc = 0.0 + 0.0j
            for j in range(ne):
                if j != k:
                    acc += Xinv_all[g, k, j] * X_sym[g, new_orb, idx[j]]
            r = -acc
            ratios_out[g] = r
            ar = abs(r)
            if ar > 1e-14:
                new_phases[g] = phase_all[g] * (r / ar)
                new_logs[g] = logabs_all[g] + math.log(ar)
            else:
                new_phases[g] = 0.0 + 0.0j
                new_logs[g] = -1e300
        else:
            ratios_out[g] = 0.0 + 0.0j
            for a in range(ne):
                ia = new_idx[a]
                tmpX[a, a] = 0.0 + 0.0j
                for b in range(a + 1, ne):
                    v = X_sym[g, ia, new_idx[b]]
                    tmpX[a, b] = v
                    tmpX[b, a] = -v
            np_g, nl_g = _c_pfaffian_slog(tmpX)
            new_phases[g] = np_g
            new_logs[g] = nl_g
    Z_new = 0.0 + 0.0j
    for g in range(G):
        if abs(new_phases[g]) > 0.5:
            d = new_logs[g] - max_ld
            if d > 500.0:
                d = 500.0
            Z_new += chi_sym[g] * new_phases[g] * math.exp(d)
    return Z_new / Z_curr


@njit(cache=True)
def _c_pfaffian_update_rank1_all(k: int, new_orb: int, idx: np.ndarray,
                                 X_sym: np.ndarray, X_all: np.ndarray,
                                 Xinv_all: np.ndarray, logabs_all: np.ndarray,
                                 phase_all: np.ndarray, ratios: np.ndarray):
    G = X_sym.shape[0]
    ne = len(idx)
    idx[k] = new_orb
    u_buf = np.empty(ne, dtype=np.complex128)
    p_buf = np.empty(ne, dtype=np.complex128)

    for g in range(G):
        X_all[g, k, k] = 0.0 + 0.0j
        for j in range(ne):
            if j != k:
                v = X_sym[g, new_orb, idx[j]]
                X_all[g, k, j] = v
                X_all[g, j, k] = -v
        r = ratios[g]
        ar = abs(r)
        if abs(phase_all[g]) > 0.5 and ar > 1e-7:
            for i in range(ne):
                p_buf[i] = Xinv_all[g, i, k]
                acc = 0.0 + 0.0j
                for m in range(ne):
                    if m != k:
                        acc += Xinv_all[g, i, m] * X_all[g, k, m]
                u_buf[i] = acc
            u_buf[k] += 1.0 + 0.0j
            inv_r = 1.0 / r
            for i in range(ne):
                pi = p_buf[i] * inv_r
                ui = u_buf[i] * inv_r
                Xinv_all[g, i, i] = 0.0 + 0.0j
                for j in range(i + 1, ne):
                    val = Xinv_all[g, i, j] + pi * u_buf[j] - ui * p_buf[j]
                    Xinv_all[g, i, j] = val
                    Xinv_all[g, j, i] = -val
            phase_all[g] *= (r / ar)
            logabs_all[g] += math.log(ar)
        else:
            ph, lp = _c_pfaffian_slog_and_inv(X_all[g], Xinv_all[g])
            phase_all[g] = ph
            logabs_all[g] = lp


@njit(cache=True)
def _c_pfaffian_ratio_rank2_all(k1: int, new_orb1: int, k2: int, new_orb2: int,
                                idx: np.ndarray, X_sym: np.ndarray, Xinv_all: np.ndarray,
                                chi_sym: np.ndarray, logabs_all: np.ndarray,
                                phase_all: np.ndarray, weights: np.ndarray,
                                Z_curr: complex) -> complex:
    G = X_sym.shape[0]
    ne = len(idx)
    has_sing = False
    for g in range(G):
        if abs(phase_all[g]) < 0.5:
            has_sing = True
            break

    if not has_sing:
        v1 = np.empty(ne, dtype=np.complex128)
        v2 = np.empty(ne, dtype=np.complex128)
        tot = 0.0 + 0.0j
        for g in range(G):
            x12 = X_sym[g, new_orb1, new_orb2]
            for j in range(ne):
                if j == k1:
                    v1[j] = 0.0 + 0.0j
                    v2[j] = -x12
                elif j == k2:
                    v1[j] = x12
                    v2[j] = 0.0 + 0.0j
                else:
                    oj = idx[j]
                    v1[j] = X_sym[g, new_orb1, oj]
                    v2[j] = X_sym[g, new_orb2, oj]
            u1_k1 = 0.0 + 0.0j
            u1_k2 = 0.0 + 0.0j
            u2_k1 = 0.0 + 0.0j
            u2_k2 = 0.0 + 0.0j
            dot_v2_u1 = 0.0 + 0.0j
            for i in range(ne):
                acc1 = 0.0 + 0.0j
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

    # Exact fallback
    max_ld = -1e300
    for g in range(G):
        if abs(phase_all[g]) > 0.5 and logabs_all[g] > max_ld:
            max_ld = logabs_all[g]
    new_idx = idx.copy()
    new_idx[k1] = new_orb1
    new_idx[k2] = new_orb2
    tmpX = np.empty((ne, ne), dtype=np.complex128)
    Z_new = 0.0 + 0.0j
    for g in range(G):
        for a in range(ne):
            ia = new_idx[a]
            tmpX[a, a] = 0.0 + 0.0j
            for b in range(a + 1, ne):
                v = X_sym[g, ia, new_idx[b]]
                tmpX[a, b] = v
                tmpX[b, a] = -v
        ph, lp = _c_pfaffian_slog(tmpX)
        if abs(ph) > 0.5:
            d = lp - max_ld
            if d > 500.0:
                d = 500.0
            Z_new += chi_sym[g] * ph * math.exp(d)
    return Z_new / Z_curr


# =============================================================================
# LAYER-ASYMMETRIC CORRELATION FACTOR (PER-LAYER GUTZWILLER + FUGACITY + JASTROW)
# =============================================================================

@njit(cache=True)
def _c_log_corr_full(n_up_occ: np.ndarray, n_dn_occ: np.ndarray, n_bar: float,
                     g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray) -> float:
    N = len(n_up_occ)
    val = 0.0
    for i in range(N):
        ni = float(n_up_occ[i] + n_dn_occ[i])
        val -= g_site[i] * float(n_up_occ[i] * n_dn_occ[i])
        val += h_site[i] * ni
        dni = ni - n_bar
        for j in range(i + 1, N):
            dnj = float(n_up_occ[j] + n_dn_occ[j]) - n_bar
            val -= v_mat[i, j] * dni * dnj
    return val


@njit(cache=True)
def _c_single_hop_log_corr_ratio(src: int, dst: int, spin: int,
                                 n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                                 T_n: np.ndarray, g_site: np.ndarray,
                                 h_site: np.ndarray, v_mat: np.ndarray) -> float:
    opp_src = n_dn_occ[src] if spin == 0 else n_up_occ[src]
    opp_dst = n_dn_occ[dst] if spin == 0 else n_up_occ[dst]
    dl = -(g_site[dst] * opp_dst - g_site[src] * opp_src)
    dl += (h_site[dst] - h_site[src])
    dl -= (T_n[dst] - T_n[src] - v_mat[src, dst])
    return dl


@njit(cache=True)
def _c_two_hop_log_corr_ratio(p: int, r: int, q: int, s: int,
                              n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                              T_n: np.ndarray, g_site: np.ndarray,
                              h_site: np.ndarray, v_mat: np.ndarray) -> float:
    """Move up p -> r AND dn q -> s simultaneously (exact O(1) differential!)."""
    # Exact change via sequential step: up p->r, then dn q->s on updated occ & T_n!
    dl1 = _c_single_hop_log_corr_ratio(p, r, 0, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
    # Effective updated occ_up at q, s and updated T_n at q, s
    up_q = n_up_occ[q]
    if q == p:
        up_q -= 1
    if q == r:
        up_q += 1
    up_s = n_up_occ[s]
    if s == p:
        up_s -= 1
    if s == r:
        up_s += 1
    Tn_q = T_n[q] + v_mat[q, r] - v_mat[q, p]
    Tn_s = T_n[s] + v_mat[s, r] - v_mat[s, p]
    dl2 = -(g_site[s] * up_s - g_site[q] * up_q) + (h_site[s] - h_site[q]) - (Tn_s - Tn_q - v_mat[q, s])
    return dl1 + dl2


@njit(cache=True)
def _c_diag_energy(n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                   U_site: np.ndarray, eps_site: np.ndarray,
                   v_edge_a: np.ndarray, v_edge_b: np.ndarray, v_edge_val: np.ndarray) -> float:
    N = len(n_up_occ)
    e = 0.0
    for i in range(N):
        e += U_site[i] * float(n_up_occ[i] * n_dn_occ[i])
        e += eps_site[i] * float(n_up_occ[i] + n_dn_occ[i])
    for k in range(len(v_edge_a)):
        a = v_edge_a[k]
        b = v_edge_b[k]
        e += v_edge_val[k] * float((n_up_occ[a] + n_dn_occ[a]) * (n_up_occ[b] + n_dn_occ[b]))
    return e


@njit(cache=True)
def _c_hd_phase_full(n_up_occ: np.ndarray, n_dn_occ: np.ndarray, phi_hd: np.ndarray) -> float:
    """Complex antisymmetric Holon-Doublon Backflow Jastrow phase:
       Theta_hd = sum_{i,j} phi_hd[i, j] * d_i * h_j   (phi_hd[j,i] = -phi_hd[i,j]).
    """
    N = len(n_up_occ)
    th = 0.0
    for i in range(N):
        if n_up_occ[i] == 1 and n_dn_occ[i] == 1:
            for j in range(N):
                if n_up_occ[j] == 0 and n_dn_occ[j] == 0:
                    th += phi_hd[i, j]
    return th


@njit(cache=True)
def _c_single_hop_hd_phase_diff(src: int, dst: int, spin: int,
                                n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                                P_d: np.ndarray, P_h: np.ndarray,
                                phi_hd: np.ndarray) -> float:
    """Exact O(1) phase change dTheta_hd for hopping spin from src -> dst."""
    o_s = n_dn_occ[src] if spin == 0 else n_up_occ[src]
    o_t = n_dn_occ[dst] if spin == 0 else n_up_occ[dst]
    dd_s = -float(o_s)
    dh_s = float(1 - o_s)
    dd_t = float(o_t)
    dh_t = -float(1 - o_t)
    return (
        dd_s * P_h[src] + dd_t * P_h[dst]
        - dh_s * P_d[src] - dh_t * P_d[dst]
        + phi_hd[src, dst] * (dd_s * dh_t - dd_t * dh_s)
    )


@njit(cache=True)
def _c_local_energy(idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
                    n_up_occ: np.ndarray, n_dn_occ: np.ndarray, T_n: np.ndarray,
                    P_d: np.ndarray, P_h: np.ndarray, phi_hd: np.ndarray, has_hd: bool,
                    X_sym: np.ndarray, Xinv_all: np.ndarray,
                    chi_sym: np.ndarray, logabs_all: np.ndarray,
                    phase_all: np.ndarray, weights: np.ndarray, Z_curr: complex,
                    g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray,
                    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
                    U_site: np.ndarray, eps_site: np.ndarray,
                    v_edge_a: np.ndarray, v_edge_b: np.ndarray, v_edge_val: np.ndarray) -> complex:
    N = len(n_up_occ)
    n_p = len(r_up)
    ratios_tmp = np.empty(X_sym.shape[0], dtype=np.complex128)
    e_loc = _c_diag_energy(n_up_occ, n_dn_occ, U_site, eps_site, v_edge_a, v_edge_b, v_edge_val) + 0.0j

    for a in range(n_p):
        src = r_up[a]
        deg = hop_deg[src]
        for k_nb in range(deg):
            dst = hop_nbrs[src, k_nb]
            if n_up_occ[dst] == 0:
                r_pf = _c_pfaffian_ratio_rank1_all(
                    a, dst, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    phase_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) > 1e-15:
                    dl = _c_single_hop_log_corr_ratio(src, dst, 0, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                    if has_hd:
                        dth = _c_single_hop_hd_phase_diff(src, dst, 0, n_up_occ, n_dn_occ, P_d, P_h, phi_hd)
                        r_tot = r_pf * math.exp(dl) * complex(math.cos(dth), math.sin(dth))
                    else:
                        r_tot = r_pf * math.exp(dl)
                    e_loc += hop_amp[src, k_nb] * r_tot

    for b in range(n_p):
        src = r_dn[b]
        deg = hop_deg[src]
        for k_nb in range(deg):
            dst = hop_nbrs[src, k_nb]
            if n_dn_occ[dst] == 0:
                r_pf = _c_pfaffian_ratio_rank1_all(
                    n_p + b, dst + N, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    phase_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) > 1e-15:
                    dl = _c_single_hop_log_corr_ratio(src, dst, 1, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                    if has_hd:
                        dth = _c_single_hop_hd_phase_diff(src, dst, 1, n_up_occ, n_dn_occ, P_d, P_h, phi_hd)
                        r_tot = r_pf * math.exp(dl) * complex(math.cos(dth), math.sin(dth))
                    else:
                        r_tot = r_pf * math.exp(dl)
                    e_loc += hop_amp[src, k_nb] * r_tot

    return e_loc


@njit(cache=True)
def _c_local_energy_and_dH(
    idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
    n_up_occ: np.ndarray, n_dn_occ: np.ndarray, T_n: np.ndarray,
    P_d: np.ndarray, P_h: np.ndarray, phi_hd: np.ndarray, has_hd: bool,
    X_sym: np.ndarray, Xinv_all: np.ndarray,
    chi_sym: np.ndarray, logabs_all: np.ndarray,
    phase_all: np.ndarray, weights: np.ndarray, Z_curr: complex,
    g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray,
    site_layer: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, dhop_amp: np.ndarray, hop_deg: np.ndarray,
    U_site: np.ndarray, eps_site: np.ndarray,
    v_edge_a: np.ndarray, v_edge_b: np.ndarray, v_edge_val: np.ndarray,
):
    """
    Simultaneously evaluates local energy E_loc AND exact layer-resolved Hellmann-Feynman
    Meissner current operator dH/dA0 = dH_dia + dH_para (at ZERO extra Pfaffian ratio cost!).
    Returns (e_loc, dia0, dia1, para0, para1) where:
      - dia_z  = Re(dT_z) * Re(ratio)   -> +N_w_z * A0 * K_dia_z
      - para_z = -Im(dT_z) * Im(ratio)  -> -N_w_z * A0 * Lambda_para_z
      - (dia_z + para_z) / (N_w_z * A0) -> exact D_s^{HF, z} / pi
    """
    N = len(n_up_occ)
    n_p = len(r_up)
    ratios_tmp = np.empty(X_sym.shape[0], dtype=np.complex128)
    e_loc = _c_diag_energy(n_up_occ, n_dn_occ, U_site, eps_site, v_edge_a, v_edge_b, v_edge_val) + 0.0j
    dia0 = 0.0
    dia1 = 0.0
    para0 = 0.0
    para1 = 0.0

    for a in range(n_p):
        src = r_up[a]
        deg = hop_deg[src]
        z = site_layer[src]
        for k_nb in range(deg):
            dst = hop_nbrs[src, k_nb]
            if n_up_occ[dst] == 0:
                r_pf = _c_pfaffian_ratio_rank1_all(
                    a, dst, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    phase_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) > 1e-15:
                    dl = _c_single_hop_log_corr_ratio(src, dst, 0, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                    if has_hd:
                        dth = _c_single_hop_hd_phase_diff(src, dst, 0, n_up_occ, n_dn_occ, P_d, P_h, phi_hd)
                        r_tot = r_pf * math.exp(dl) * complex(math.cos(dth), math.sin(dth))
                    else:
                        r_tot = r_pf * math.exp(dl)
                    e_loc += hop_amp[src, k_nb] * r_tot
                    dt = dhop_amp[src, k_nb]
                    if dt.real != 0.0 or dt.imag != 0.0:
                        dd = dt.real * r_tot.real
                        dp = -dt.imag * r_tot.imag
                        if z == 0:
                            dia0 += dd
                            para0 += dp
                        else:
                            dia1 += dd
                            para1 += dp

    for b in range(n_p):
        src = r_dn[b]
        deg = hop_deg[src]
        z = site_layer[src]
        for k_nb in range(deg):
            dst = hop_nbrs[src, k_nb]
            if n_dn_occ[dst] == 0:
                r_pf = _c_pfaffian_ratio_rank1_all(
                    n_p + b, dst + N, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    phase_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) > 1e-15:
                    dl = _c_single_hop_log_corr_ratio(src, dst, 1, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                    if has_hd:
                        dth = _c_single_hop_hd_phase_diff(src, dst, 1, n_up_occ, n_dn_occ, P_d, P_h, phi_hd)
                        r_tot = r_pf * math.exp(dl) * complex(math.cos(dth), math.sin(dth))
                    else:
                        r_tot = r_pf * math.exp(dl)
                    e_loc += hop_amp[src, k_nb] * r_tot
                    dt = dhop_amp[src, k_nb]
                    if dt.real != 0.0 or dt.imag != 0.0:
                        dd = dt.real * r_tot.real
                        dp = -dt.imag * r_tot.imag
                        if z == 0:
                            dia0 += dd
                            para0 += dp
                        else:
                            dia1 += dd
                            para1 += dp

    return e_loc, dia0, dia1, para0, para1


@njit(cache=True)
def _c_compute_O_row(r_up: np.ndarray, r_dn: np.ndarray,
                     n_up_occ: np.ndarray, n_dn_occ: np.ndarray, n_bar: float,
                     site_layer: np.ndarray, n_g_params: int, use_h_L1: bool,
                     dist_class: np.ndarray, n_dist_classes: int, use_jastrow: bool,
                     hd_class: np.ndarray, hd_sign: np.ndarray, n_hd_classes: int, use_hd_backflow: bool,
                     Xinv_all: np.ndarray, weights: np.ndarray,
                     branch_perm: np.ndarray, branch_c: np.ndarray, branch_s: np.ndarray,
                     F_tying_map: np.ndarray, F_tying_sign: np.ndarray, n_F_params: int,
                     opt_imag_F: bool, O_out: np.ndarray):
    """
    Exact complex log-derivative O_k(x) = d ln Psi(x) / d theta_k for real parameters theta:
      [0 .. n_g_params-1]           : Gutzwiller (g_L0[, g_L1])
      [+1 if use_h_L1]              : Layer-1 fugacity h_L1
      [+n_dist_classes if jastrow]  : Charge Jastrow v_c
      [+n_hd_classes if hd_bf]      : Holon-Doublon Backflow phase phi_hd (purely imaginary O_k!)
      [+n_F_params]                 : Re(F_tied)
      [+n_F_params if opt_imag_F]   : Im(F_tied)  (= i * O_{Re(F_tied)} by holomorphicity!)
    """
    N = len(n_up_occ)
    n_p = len(r_up)
    O_out[:] = 0.0 + 0.0j
    pos = 0

    # 1. Gutzwiller
    if n_g_params == 1:
        d0 = 0.0
        for i in range(N):
            d0 += float(n_up_occ[i] * n_dn_occ[i])
        O_out[pos] = -d0
    else:
        d0 = 0.0
        d1 = 0.0
        for i in range(N):
            di = float(n_up_occ[i] * n_dn_occ[i])
            if site_layer[i] == 0:
                d0 += di
            else:
                d1 += di
        O_out[pos] = -d0
        O_out[pos + 1] = -d1
    pos += n_g_params

    # 2. Layer-1 fugacity h_L1
    if use_h_L1:
        n1 = 0.0
        for i in range(N):
            if site_layer[i] == 1:
                n1 += float(n_up_occ[i] + n_dn_occ[i])
        O_out[pos] = n1
        pos += 1

    # 3. Charge Jastrow
    if use_jastrow:
        for i in range(N):
            dni = float(n_up_occ[i] + n_dn_occ[i]) - n_bar
            for j in range(i + 1, N):
                c = dist_class[i, j]
                if c >= 0:
                    dnj = float(n_up_occ[j] + n_dn_occ[j]) - n_bar
                    O_out[pos + c] -= dni * dnj
        pos += n_dist_classes

    # 3b. Complex Holon-Doublon Backflow Jastrow phase phi_hd
    if use_hd_backflow:
        for i in range(N):
            if n_up_occ[i] == 1 and n_dn_occ[i] == 1:
                for j in range(N):
                    if n_up_occ[j] == 0 and n_dn_occ[j] == 0:
                        c = hd_class[i, j]
                        if c >= 0:
                            O_out[pos + c] += 1j * hd_sign[i, j]
        pos += n_hd_classes

    # 4. Complex Pairing amplitudes Re(F_tied) and Im(F_tied)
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
        w_cs = wg * (cb * sb)
        w_c2 = wg * (cb * cb)
        w_s2 = wg * (sb * sb)

        for a in range(n_p):
            u_perm[a] = branch_perm[g, r_up[a]]
            d_perm[a] = branch_perm[g, r_dn[a]]

        if use_tying:
            if abs(w_cs) > 1e-16:
                for a in range(n_p):
                    ua = u_perm[a]
                    da = d_perm[a]
                    for b in range(n_p):
                        if a != b:
                            ub = u_perm[b]
                            oid = F_tying_map[ua, ub]
                            if oid >= 0:
                                O_out[pos + oid] += F_tying_sign[ua, ub] * w_cs * Xinv_all[g, a, b]
                            db = d_perm[b]
                            oid2 = F_tying_map[da, db]
                            if oid2 >= 0:
                                O_out[pos + oid2] -= F_tying_sign[da, db] * w_cs * Xinv_all[g, n_p + a, n_p + b]
            for a in range(n_p):
                ua = u_perm[a]
                for b in range(n_p):
                    db = d_perm[b]
                    yba = Xinv_all[g, n_p + b, a]
                    oid1 = F_tying_map[ua, db]
                    if oid1 >= 0 and abs(w_c2) > 1e-16:
                        O_out[pos + oid1] += F_tying_sign[ua, db] * w_c2 * yba
                    oid2 = F_tying_map[db, ua]
                    if oid2 >= 0 and abs(w_s2) > 1e-16:
                        O_out[pos + oid2] += F_tying_sign[db, ua] * w_s2 * yba
        else:
            if abs(w_cs) > 1e-16:
                for a in range(n_p):
                    ua = u_perm[a]
                    da = d_perm[a]
                    for b in range(n_p):
                        if a != b:
                            O_out[pos + ua * N + u_perm[b]] += w_cs * Xinv_all[g, a, b]
                            O_out[pos + da * N + d_perm[b]] -= w_cs * Xinv_all[g, n_p + a, n_p + b]
            for a in range(n_p):
                ua = u_perm[a]
                for b in range(n_p):
                    db = d_perm[b]
                    yba = Xinv_all[g, n_p + b, a]
                    if abs(w_c2) > 1e-16:
                        O_out[pos + ua * N + db] += w_c2 * yba
                    if abs(w_s2) > 1e-16:
                        O_out[pos + db * N + ua] += w_s2 * yba

    if opt_imag_F:
        for k in range(n_F_params):
            O_out[pos + n_F_params + k] = 1j * O_out[pos + k]


@njit(cache=True)
def _c_init_chain_state(r_up: np.ndarray, r_dn: np.ndarray, N: int, n_bar: float,
                        v_mat: np.ndarray, phi_hd: np.ndarray, has_hd: bool,
                        X_sym: np.ndarray, chi_sym: np.ndarray,
                        rng_state: np.ndarray):
    n_p = len(r_up)
    ne = 2 * n_p
    G = X_sym.shape[0]
    idx = np.empty(ne, dtype=np.int64)
    n_up_occ = np.zeros(N, dtype=np.int64)
    n_dn_occ = np.zeros(N, dtype=np.int64)
    T_n = np.zeros(N, dtype=np.float64)
    P_d = np.zeros(N, dtype=np.float64)
    P_h = np.zeros(N, dtype=np.float64)
    X_all = np.empty((G, ne, ne), dtype=np.complex128)
    Xinv_all = np.empty((G, ne, ne), dtype=np.complex128)
    logabs_all = np.empty(G, dtype=np.float64)
    phase_all = np.empty(G, dtype=np.complex128)
    weights = np.empty(G, dtype=np.complex128)

    for attempt in range(30):
        n_up_occ[:] = 0
        n_dn_occ[:] = 0
        for a in range(n_p):
            idx[a] = r_up[a]
            idx[n_p + a] = r_dn[a] + N
            n_up_occ[r_up[a]] = 1
            n_dn_occ[r_dn[a]] = 1
        _c_build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, phase_all)
        Z = _c_compute_branch_weights(chi_sym, logabs_all, phase_all, weights)
        if abs(Z) > 1e-12:
            break
        # Randomize configuration if nodal
        for a in range(n_p):
            while True:
                s = int(_rng_randint(rng_state, N))
                dup = False
                for p in range(a):
                    if r_up[p] == s:
                        dup = True
                        break
                if not dup:
                    r_up[a] = s
                    break
            while True:
                s = int(_rng_randint(rng_state, N))
                dup = False
                for p in range(a):
                    if r_dn[p] == s:
                        dup = True
                        break
                if not dup:
                    r_dn[a] = s
                    break

    for i in range(N):
        acc = 0.0
        for j in range(N):
            if j != i:
                acc += v_mat[i, j] * (float(n_up_occ[j] + n_dn_occ[j]) - n_bar)
        T_n[i] = acc
    if has_hd:
        for i in range(N):
            ad = 0.0
            ah = 0.0
            for j in range(N):
                if n_up_occ[j] == 1 and n_dn_occ[j] == 1:
                    ad += phi_hd[i, j]
                elif n_up_occ[j] == 0 and n_dn_occ[j] == 0:
                    ah += phi_hd[i, j]
            P_d[i] = ad
            P_h[i] = ah

    return idx, n_up_occ, n_dn_occ, T_n, P_d, P_h, X_all, Xinv_all, logabs_all, phase_all, weights, Z


@njit(cache=True)
def _c_mcmc_sweep(r_up: np.ndarray, r_dn: np.ndarray, idx: np.ndarray,
                  n_up_occ: np.ndarray, n_dn_occ: np.ndarray, T_n: np.ndarray,
                  P_d: np.ndarray, P_h: np.ndarray, phi_hd: np.ndarray, has_hd: bool,
                  X_sym: np.ndarray, X_all: np.ndarray, Xinv_all: np.ndarray,
                  chi_sym: np.ndarray, logabs_all: np.ndarray,
                  phase_all: np.ndarray, weights: np.ndarray, Z_curr: complex,
                  g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray,
                  nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                  n_steps: int, rng_state: np.ndarray) -> complex:
    N = len(n_up_occ)
    n_p = len(r_up)
    G = X_sym.shape[0]
    ratios_tmp = np.empty(G, dtype=np.complex128)

    for _ in range(n_steps):
        u_mv = _rng_uniform(rng_state)
        if u_mv < 0.88:
            spin = 0 if _rng_uniform(rng_state) < 0.5 else 1
            if spin == 0:
                a = int(_rng_randint(rng_state, n_p))
                src = r_up[a]
                if u_mv < 0.60 and nn_deg[src] > 0:
                    dst = nn_nbrs[src, int(_rng_randint(rng_state, nn_deg[src]))]
                else:
                    dst = int(_rng_randint(rng_state, N))
                if n_up_occ[dst] == 1:
                    continue
                r_pf = _c_pfaffian_ratio_rank1_all(
                    a, dst, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    phase_all, weights, Z_curr, ratios_tmp
                )
                ar = abs(r_pf)
                if ar < 1e-14:
                    continue
                dl = _c_single_hop_log_corr_ratio(src, dst, 0, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                prob = (ar * ar) * math.exp(2.0 * dl)
                if prob >= 1.0 or _rng_uniform(rng_state) < prob:
                    _c_pfaffian_update_rank1_all(a, dst, idx, X_sym, X_all, Xinv_all, logabs_all, phase_all, ratios_tmp)
                    Z_curr = _c_compute_branch_weights(chi_sym, logabs_all, phase_all, weights)
                    r_up[a] = dst
                    n_up_occ[src] = 0
                    n_up_occ[dst] = 1
                    if has_hd:
                        os_i = n_dn_occ[src]
                        ot_i = n_dn_occ[dst]
                        dd_s = -float(os_i)
                        dh_s = float(1 - os_i)
                        dd_t = float(ot_i)
                        dh_t = -float(1 - ot_i)
                        for j in range(N):
                            T_n[j] += v_mat[j, dst] - v_mat[j, src]
                            P_d[j] += phi_hd[j, src] * dd_s + phi_hd[j, dst] * dd_t
                            P_h[j] += phi_hd[j, src] * dh_s + phi_hd[j, dst] * dh_t
                    else:
                        for j in range(N):
                            T_n[j] += v_mat[j, dst] - v_mat[j, src]
            else:
                b = int(_rng_randint(rng_state, n_p))
                src = r_dn[b]
                if u_mv < 0.60 and nn_deg[src] > 0:
                    dst = nn_nbrs[src, int(_rng_randint(rng_state, nn_deg[src]))]
                else:
                    dst = int(_rng_randint(rng_state, N))
                if n_dn_occ[dst] == 1:
                    continue
                r_pf = _c_pfaffian_ratio_rank1_all(
                    n_p + b, dst + N, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    phase_all, weights, Z_curr, ratios_tmp
                )
                ar = abs(r_pf)
                if ar < 1e-14:
                    continue
                dl = _c_single_hop_log_corr_ratio(src, dst, 1, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                prob = (ar * ar) * math.exp(2.0 * dl)
                if prob >= 1.0 or _rng_uniform(rng_state) < prob:
                    _c_pfaffian_update_rank1_all(n_p + b, dst + N, idx, X_sym, X_all, Xinv_all, logabs_all, phase_all, ratios_tmp)
                    Z_curr = _c_compute_branch_weights(chi_sym, logabs_all, phase_all, weights)
                    r_dn[b] = dst
                    n_dn_occ[src] = 0
                    n_dn_occ[dst] = 1
                    if has_hd:
                        os_i = n_up_occ[src]
                        ot_i = n_up_occ[dst]
                        dd_s = -float(os_i)
                        dh_s = float(1 - os_i)
                        dd_t = float(ot_i)
                        dh_t = -float(1 - ot_i)
                        for j in range(N):
                            T_n[j] += v_mat[j, dst] - v_mat[j, src]
                            P_d[j] += phi_hd[j, src] * dd_s + phi_hd[j, dst] * dd_t
                            P_h[j] += phi_hd[j, src] * dh_s + phi_hd[j, dst] * dh_t
                    else:
                        for j in range(N):
                            T_n[j] += v_mat[j, dst] - v_mat[j, src]
        else:
            # Spin exchange move (singly occupied up at i, singly occupied dn at j)
            a = int(_rng_randint(rng_state, n_p))
            b = int(_rng_randint(rng_state, n_p))
            i_u = r_up[a]
            j_d = r_dn[b]
            if i_u == j_d or n_dn_occ[i_u] == 1 or n_up_occ[j_d] == 1:
                continue
            r_pf = _c_pfaffian_ratio_rank2_all(
                a, j_d, n_p + b, i_u + N, idx, X_sym, Xinv_all,
                chi_sym, logabs_all, phase_all, weights, Z_curr
            )
            ar = abs(r_pf)
            if ar < 1e-14:
                continue
            # Density at every site is unchanged -> dl_corr == 0 identically!
            prob = ar * ar
            if prob >= 1.0 or _rng_uniform(rng_state) < prob:
                r1 = _c_pfaffian_ratio_rank1_all(
                    a, j_d, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    phase_all, weights, Z_curr, ratios_tmp
                )
                _c_pfaffian_update_rank1_all(a, j_d, idx, X_sym, X_all, Xinv_all, logabs_all, phase_all, ratios_tmp)
                Z_mid = _c_compute_branch_weights(chi_sym, logabs_all, phase_all, weights)
                if abs(Z_mid) > 1e-12:
                    _ = _c_pfaffian_ratio_rank1_all(
                        n_p + b, i_u + N, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                        phase_all, weights, Z_mid, ratios_tmp
                    )
                    _c_pfaffian_update_rank1_all(n_p + b, i_u + N, idx, X_sym, X_all, Xinv_all, logabs_all, phase_all, ratios_tmp)
                else:
                    idx[n_p + b] = i_u + N
                    _c_build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, phase_all)
                Z_curr = _c_compute_branch_weights(chi_sym, logabs_all, phase_all, weights)
                r_up[a] = j_d
                r_dn[b] = i_u
                n_up_occ[i_u] = 0
                n_up_occ[j_d] = 1
                n_dn_occ[j_d] = 0
                n_dn_occ[i_u] = 1
    return Z_curr


@njit(nogil=True, cache=True)
def _c_sr_sample_one_chain(
    r_up_init: np.ndarray, r_dn_init: np.ndarray, N: int, n_bar: float,
    X_sym: np.ndarray, chi_sym: np.ndarray,
    branch_perm: np.ndarray, branch_c: np.ndarray, branch_s: np.ndarray,
    g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray,
    phi_hd: np.ndarray, has_hd: bool,
    site_layer: np.ndarray, n_g_params: int, use_h_L1: bool,
    dist_class: np.ndarray, n_dist_classes: int, use_jastrow: bool,
    hd_class: np.ndarray, hd_sign: np.ndarray, n_hd_classes: int, use_hd_backflow: bool,
    F_tying_map: np.ndarray, F_tying_sign: np.ndarray, n_F_params: int, opt_imag_F: bool,
    nn_nbrs: np.ndarray, nn_deg: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
    U_site: np.ndarray, eps_site: np.ndarray,
    v_edge_a: np.ndarray, v_edge_b: np.ndarray, v_edge_val: np.ndarray,
    burn_in_sweeps: int, n_samples: int, thin_steps: int, seed: uint64,
    E_out: np.ndarray, O_out: np.ndarray, r_up_end: np.ndarray, r_dn_end: np.ndarray,
):
    rng_state = np.array([seed if seed != uint64(0) else uint64(88172645463325252)], dtype=np.uint64)
    r_up = r_up_init.copy()
    r_dn = r_dn_init.copy()
    n_p = len(r_up)
    (idx, n_up_occ, n_dn_occ, T_n, P_d, P_h,
     X_all, Xinv_all, logabs_all, phase_all, weights, Z_curr) = _c_init_chain_state(
        r_up, r_dn, N, n_bar, v_mat, phi_hd, has_hd, X_sym, chi_sym, rng_state
    )
    sweep_steps = max(2 * n_p, 8)
    for sw in range(burn_in_sweeps):
        Z_curr = _c_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, P_d, P_h, phi_hd, has_hd,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, phase_all, weights, Z_curr,
            g_site, h_site, v_mat, nn_nbrs, nn_deg, sweep_steps, rng_state
        )
        if sw % 4 == 3:
            _c_build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, phase_all)
            Z_curr = _c_compute_branch_weights(chi_sym, logabs_all, phase_all, weights)

    for s in range(n_samples):
        Z_curr = _c_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, P_d, P_h, phi_hd, has_hd,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, phase_all, weights, Z_curr,
            g_site, h_site, v_mat, nn_nbrs, nn_deg, thin_steps, rng_state
        )
        if s % 8 == 7:
            _c_build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, phase_all)
            Z_curr = _c_compute_branch_weights(chi_sym, logabs_all, phase_all, weights)

        E_out[s] = _c_local_energy(
            idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, P_d, P_h, phi_hd, has_hd,
            X_sym, Xinv_all, chi_sym, logabs_all, phase_all, weights, Z_curr,
            g_site, h_site, v_mat, hop_nbrs, hop_amp, hop_deg,
            U_site, eps_site, v_edge_a, v_edge_b, v_edge_val
        )
        _c_compute_O_row(
            r_up, r_dn, n_up_occ, n_dn_occ, n_bar,
            site_layer, n_g_params, use_h_L1,
            dist_class, n_dist_classes, use_jastrow,
            hd_class, hd_sign, n_hd_classes, use_hd_backflow,
            Xinv_all, weights, branch_perm, branch_c, branch_s,
            F_tying_map, F_tying_sign, n_F_params, opt_imag_F, O_out[s]
        )
    r_up_end[:] = r_up
    r_dn_end[:] = r_dn


@njit(nogil=True, cache=True)
def _c_measure_obs_one_chain(
    r_up_init: np.ndarray, r_dn_init: np.ndarray, N: int, n_bar: float,
    X_sym: np.ndarray, chi_sym: np.ndarray,
    g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray,
    phi_hd: np.ndarray, has_hd: bool,
    site_layer: np.ndarray,
    nn_nbrs: np.ndarray, nn_deg: np.ndarray,
    bond_a: np.ndarray, bond_b: np.ndarray,
    rung_a: np.ndarray, rung_b: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, dhop_amp: np.ndarray, hop_deg: np.ndarray,
    U_site: np.ndarray, eps_site: np.ndarray,
    v_edge_a: np.ndarray, v_edge_b: np.ndarray, v_edge_val: np.ndarray,
    burn_in_sweeps: int, n_samples: int, thin_steps: int,
    compute_pairing: bool, seed: uint64,
    E_out: np.ndarray, dH_out: np.ndarray,
    n_site_acc: np.ndarray, docc_site_acc: np.ndarray,
    rung_ss_acc: np.ndarray, phi_acc: np.ndarray, phi_rung_acc: np.ndarray,
    r_up_end: np.ndarray, r_dn_end: np.ndarray,
):
    """Fast nogil measurement of complex E_loc, layer densities/docc, rung <S.S>, & pairing."""
    rng_state = np.array([seed if seed != uint64(0) else uint64(88172645463325252)], dtype=np.uint64)
    r_up = r_up_init.copy()
    r_dn = r_dn_init.copy()
    n_p = len(r_up)
    n_bonds = len(bond_a)
    n_rungs = len(rung_a)
    ratios_tmp = np.empty(X_sym.shape[0], dtype=np.complex128)
    (idx, n_up_occ, n_dn_occ, T_n, P_d, P_h,
     X_all, Xinv_all, logabs_all, phase_all, weights, Z_curr) = _c_init_chain_state(
        r_up, r_dn, N, n_bar, v_mat, phi_hd, has_hd, X_sym, chi_sym, rng_state
    )
    sweep_steps = max(2 * n_p, 8)
    for sw in range(burn_in_sweeps):
        Z_curr = _c_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, P_d, P_h, phi_hd, has_hd,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, phase_all, weights, Z_curr,
            g_site, h_site, v_mat, nn_nbrs, nn_deg, sweep_steps, rng_state
        )
        if sw % 4 == 3:
            _c_build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, phase_all)
            Z_curr = _c_compute_branch_weights(chi_sym, logabs_all, phase_all, weights)

    n_site_acc[:] = 0.0
    docc_site_acc[:] = 0.0
    rung_ss_acc[:] = 0.0
    phi_acc[:, :] = 0.0
    phi_rung_acc[:, :] = 0.0
    up_pos = np.full(N, -1, dtype=np.int64)
    dn_pos = np.full(N, -1, dtype=np.int64)

    for s in range(n_samples):
        Z_curr = _c_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, P_d, P_h, phi_hd, has_hd,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, phase_all, weights, Z_curr,
            g_site, h_site, v_mat, nn_nbrs, nn_deg, thin_steps, rng_state
        )
        if s % 6 == 5:
            _c_build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, phase_all)
            Z_curr = _c_compute_branch_weights(chi_sym, logabs_all, phase_all, weights)

        e_val, dia0, dia1, para0, para1 = _c_local_energy_and_dH(
            idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, P_d, P_h, phi_hd, has_hd,
            X_sym, Xinv_all, chi_sym, logabs_all, phase_all, weights, Z_curr,
            g_site, h_site, v_mat, site_layer,
            hop_nbrs, hop_amp, dhop_amp, hop_deg,
            U_site, eps_site, v_edge_a, v_edge_b, v_edge_val
        )
        E_out[s] = e_val
        dH_out[s, 0] = dia0
        dH_out[s, 1] = dia1
        dH_out[s, 2] = para0
        dH_out[s, 3] = para1
        for i in range(N):
            n_site_acc[i] += float(n_up_occ[i] + n_dn_occ[i])
            docc_site_acc[i] += float(n_up_occ[i] * n_dn_occ[i])

        up_pos[:] = -1
        dn_pos[:] = -1
        for a in range(n_p):
            up_pos[r_up[a]] = a
            dn_pos[r_dn[a]] = a

        # Rung <S_i . S_j> = Sz_i Sz_j + 0.5*(S+_i S-_j + S-_i S+_j)
        for rg in range(n_rungs):
            i0 = rung_a[rg]
            i1 = rung_b[rg]
            sz0 = 0.5 * float(n_up_occ[i0] - n_dn_occ[i0])
            sz1 = 0.5 * float(n_up_occ[i1] - n_dn_occ[i1])
            acc_rg = sz0 * sz1
            if n_up_occ[i0] == 1 and n_dn_occ[i0] == 0 and n_up_occ[i1] == 0 and n_dn_occ[i1] == 1:
                r_pf = _c_pfaffian_ratio_rank2_all(
                    up_pos[i0], i1, n_p + dn_pos[i1], i0 + N, idx, X_sym, Xinv_all,
                    chi_sym, logabs_all, phase_all, weights, Z_curr
                )
                acc_rg += 0.5 * (-r_pf.real)
            elif n_up_occ[i1] == 1 and n_dn_occ[i1] == 0 and n_up_occ[i0] == 0 and n_dn_occ[i0] == 1:
                r_pf = _c_pfaffian_ratio_rank2_all(
                    up_pos[i1], i0, n_p + dn_pos[i0], i1 + N, idx, X_sym, Xinv_all,
                    chi_sym, logabs_all, phase_all, weights, Z_curr
                )
                acc_rg += 0.5 * (-r_pf.real)
            rung_ss_acc[rg] += acc_rg

        if compute_pairing:
            # Generic bond singlet pairing <Delta+_u Delta_v> for intralayer NN & rungs
            for mode_b in range(2):
                ba = bond_a if mode_b == 0 else rung_a
                bb = bond_b if mode_b == 0 else rung_b
                nb = n_bonds if mode_b == 0 else n_rungs
                out_m = phi_acc if mode_b == 0 else phi_rung_acc
                for u in range(nb):
                    i = ba[u]
                    ip = bb[u]
                    u0 = (n_up_occ[i] == 1 and n_dn_occ[ip] == 1)
                    u1 = (n_up_occ[ip] == 1 and n_dn_occ[i] == 1)
                    if not (u0 or u1):
                        continue
                    for v in range(nb):
                        j = ba[v]
                        jp = bb[v]
                        acc = 0.0
                        for mu in range(2):
                            if mu == 0:
                                if not u0:
                                    continue
                                p, q = i, ip
                            else:
                                if not u1:
                                    continue
                                p, q = ip, i
                            a_sl = up_pos[p]
                            b_sl = dn_pos[q]
                            for mv in range(2):
                                r, s_st = (j, jp) if mv == 0 else (jp, j)
                                if (r != p and n_up_occ[r] == 1) or (s_st != q and n_dn_occ[s_st] == 1):
                                    continue
                                if r == p and s_st == q:
                                    acc += 1.0
                                elif r == p:
                                    r_pf = _c_pfaffian_ratio_rank1_all(
                                        n_p + b_sl, s_st + N, idx, X_sym, Xinv_all, chi_sym,
                                        logabs_all, phase_all, weights, Z_curr, ratios_tmp
                                    )
                                    if abs(r_pf) > 1e-15:
                                        dl = _c_single_hop_log_corr_ratio(q, s_st, 1, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                                        acc += r_pf.real * math.exp(dl)
                                elif s_st == q:
                                    r_pf = _c_pfaffian_ratio_rank1_all(
                                        a_sl, r, idx, X_sym, Xinv_all, chi_sym,
                                        logabs_all, phase_all, weights, Z_curr, ratios_tmp
                                    )
                                    if abs(r_pf) > 1e-15:
                                        dl = _c_single_hop_log_corr_ratio(p, r, 0, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                                        acc += r_pf.real * math.exp(dl)
                                else:
                                    r_pf = _c_pfaffian_ratio_rank2_all(
                                        a_sl, r, n_p + b_sl, s_st + N, idx, X_sym, Xinv_all,
                                        chi_sym, logabs_all, phase_all, weights, Z_curr
                                    )
                                    if abs(r_pf) > 1e-15:
                                        dl = _c_two_hop_log_corr_ratio(p, r, q, s_st, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                                        acc += r_pf.real * math.exp(dl)
                        out_m[u, v] += 0.5 * acc

    inv_ns = 1.0 / float(n_samples)
    n_site_acc[:] *= inv_ns
    docc_site_acc[:] *= inv_ns
    rung_ss_acc[:] *= inv_ns
    if compute_pairing:
        phi_acc[:, :] *= inv_ns
        phi_rung_acc[:, :] *= inv_ns
    r_up_end[:] = r_up
    r_dn_end[:] = r_dn


# =============================================================================
# ASYMMETRIC BILAYER TYING & INITIALIZATION
# =============================================================================

def make_heterobilayer_2sub_tying(lat: BilayerLatticeVMC, allow_y_stripe: bool = False):
    """
    2-sublattice checkerboard tying for LAYER-ASYMMETRIC bilayers (NO z -> 1-z swap!).
    Allows Layer 0 (Mott/Cuprate), Layer 1 (Metal/Stiffness), and Interlayer (0-1, 1-0)
    pairing blocks to optimize completely independently!
    If allow_y_stripe=True (for transverse A(y) = A0 cos(q_y y) Meissner field!),
    only enforces x-translations (every y-row optimizes independently so the complex
    wavefunction can fully screen the transverse magnetic field B_z(y)!).
    """
    N = lat.n_sites
    lx, ly = lat.lx, lat.ly
    perms = []
    if allow_y_stripe:
        # Preserve translation along x AND exact y-reflection y -> (-y) % ly
        # (both leave A_x(y) = A0 cos(2*pi*y/Ly), midpoint cos(qy*(y+0.5)), and sinc(qy*dy/2)
        # 100% invariant, while leaving every independent y-row & layer free to carry Meissner current!)
        for dx in range(lx):
            for y_flip in (0, 1):
                p = np.empty(N, dtype=np.int64)
                for i in range(N):
                    x, y, z = int(lat.coords[i, 0]), int(lat.coords[i, 1]), int(lat.coords[i, 2])
                    yn = (-y) % ly if y_flip else y
                    p[i] = lat.site((x + dx) % lx, yn, z)
                perms.append((p, False))
    else:
        for dx in range(lx):
            for dy in range(ly):
                if (dx + dy) % 2 == 0:
                    p = np.empty(N, dtype=np.int64)
                    for i in range(N):
                        x, y, z = int(lat.coords[i, 0]), int(lat.coords[i, 1]), int(lat.coords[i, 2])
                        p[i] = lat.site((x + dx) % lx, (y + dy) % ly, z)
                    perms.append((p, False))
        # Checkerboard shift + spin flip (preserves Néel AFM within each layer separately)
        p_sh = np.empty(N, dtype=np.int64)
        for i in range(N):
            x, y, z = int(lat.coords[i, 0]), int(lat.coords[i, 1]), int(lat.coords[i, 2])
            p_sh[i] = lat.site((x + 1) % lx, y, z)
        perms.append((p_sh, True))

    parent = np.arange(N * N, dtype=np.int64)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for p, do_T in perms:
        for i in range(N):
            pi = p[i]
            for j in range(N):
                pj = p[j]
                union(i * N + j, (pj * N + pi) if do_T else (pi * N + pj))

    roots = {}
    tmap = np.empty((N, N), dtype=np.int64)
    for i in range(N):
        for j in range(N):
            r = find(i * N + j)
            if r not in roots:
                roots[r] = len(roots)
            tmap[i, j] = roots[r]
    return tmap, np.ones((N, N), dtype=np.float64), len(roots)


def make_heterobilayer_trans_tying(lat: BilayerLatticeVMC):
    """
    Full (dx, dy) translation-invariant tying for uniform Aharonov-Bohm flux twist
    q = (0, 0, 0) (B_z = 0 everywhere, ZERO finite-q_y Hofstadter contamination!).
    Allows Layer 0, Layer 1, and Interlayer (0-1, 1-0) blocks to optimize independently
    AND allows uniform paramagnetic current along x (do_T = False)!
    Gives ONLY 64 complex F orbits on 4x4x2 (32 sites) and 96 on 6x4x2 (48 sites).
    """
    N = lat.n_sites
    lx, ly = lat.lx, lat.ly
    parent = np.arange(N * N, dtype=np.int64)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for dx in range(lx):
        for dy in range(ly):
            p = np.empty(N, dtype=np.int64)
            for i in range(N):
                x, y, z = int(lat.coords[i, 0]), int(lat.coords[i, 1]), int(lat.coords[i, 2])
                p[i] = lat.site((x + dx) % lx, (y + dy) % ly, z)
            for i in range(N):
                pi = p[i]
                for j in range(N):
                    union(i * N + j, pi * N + p[j])

    roots = {}
    tmap = np.empty((N, N), dtype=np.int64)
    for i in range(N):
        for j in range(N):
            r = find(i * N + j)
            if r not in roots:
                roots[r] = len(roots)
            tmap[i, j] = roots[r]
    return tmap, np.ones((N, N), dtype=np.float64), len(roots)


def init_complex_bilayer_F(lat: BilayerLatticeVMC, n_p: int, T_complex: np.ndarray,
                           eps_site: np.ndarray, delta_rung: float = 0.35,
                           delta_d0: float = 0.30, delta_d1: float = 0.15,
                           m_afm0: float = 0.30, m_afm1: float = 0.05,
                           seed: int = 42) -> np.ndarray:
    """
    Complex Bogoliubov-de Gennes initialization directly incorporating the Peierls
    twisted hopping matrix T_complex (so the initial state ALREADY carries the exact
    mean-field Meissner / diamagnetic response!).
    """
    N = lat.n_sites
    h0 = T_complex + np.diag(eps_site.astype(np.complex128))
    evals = np.sort(np.real(np.linalg.eigvalsh(h0)))
    mu = 0.5 * (evals[n_p - 1] + evals[min(n_p, N - 1)])

    h_up = h0 - mu * np.eye(N, dtype=np.complex128)
    h_dn = h0 - mu * np.eye(N, dtype=np.complex128)
    for i in range(N):
        x, y, z = int(lat.coords[i, 0]), int(lat.coords[i, 1]), int(lat.coords[i, 2])
        s = 1.0 if ((x + y + z) % 2 == 0) else -1.0
        m = m_afm0 if z == 0 else m_afm1
        h_up[i, i] -= m * s
        h_dn[i, i] += m * s

    Delta = np.zeros((N, N), dtype=np.complex128)
    for (i0, i1, ph) in lat.rung_bonds:
        Delta[i0, i1] += delta_rung * ph
        Delta[i1, i0] += delta_rung * ph
    for (a, b, ph) in lat.x_bonds:
        dd = delta_d0 if lat.coords[a, 2] == 0 else delta_d1
        Delta[a, b] += dd * ph
        Delta[b, a] += dd * ph
    for (a, b, ph) in lat.y_bonds:
        dd = delta_d0 if lat.coords[a, 2] == 0 else delta_d1
        Delta[a, b] -= dd * ph
        Delta[b, a] -= dd * ph

    # Standard complex BdG: [[h_up, Delta], [Delta^+, -h_dn^*]]
    H_bdg = np.zeros((2 * N, 2 * N), dtype=np.complex128)
    H_bdg[:N, :N] = h_up
    H_bdg[N:, N:] = -h_dn.conj()
    H_bdg[:N, N:] = Delta
    H_bdg[N:, :N] = Delta.conj().T

    _, U_bdg = np.linalg.eigh(H_bdg)
    U_pos = U_bdg[:N, N:]
    V_pos = U_bdg[N:, N:]
    # Particle-hole symmetry of complex BdG: u_neg = V_pos^*, v_neg = U_pos^*
    # => exact complex pairing matrix is F = ((V_pos @ U_pos^{-1})^*)^T!
    U_reg = U_pos.conj().T @ U_pos + 1e-3 * np.eye(N, dtype=np.complex128)
    F = (V_pos @ np.linalg.solve(U_reg, U_pos.conj().T)).conj().T
    rng = np.random.default_rng(seed)
    F += 0.005 * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    F /= max(float(np.sqrt(np.mean(np.abs(F) ** 2))), 1e-8)
    return F


# =============================================================================
# HIGH-LEVEL COMPLEX-TWIST SU(2) PFAFFIAN VMC SOLVER
# =============================================================================

class ComplexPfaffianVMC:
    """
    Complex128 SU(2) Spin-Singlet Pfaffian mVMC solver for arbitrary Peierls fields
    (uniform flux twist Phi OR transverse Meissner magnetic field A(y) = A0 cos(q_y y))
    and layer-asymmetric heterobilayers.
    """

    def __init__(
        self,
        lattice: BilayerLatticeVMC,
        n_up: int,
        n_dn: int,
        t_layers=(1.0, 1.0),
        tp_layers=(-0.2, -0.2),
        U_layers=(8.0, 8.0),
        V_layers=(0.0, 0.0),
        eps_layers=(0.0, 0.0),
        t_perp: float = 1.5,
        V_perp: float = 0.0,
        peierls_alpha="x",
        peierls_q=(0.0, 0.0, 0.0),
        peierls_A0: float = 0.0,
        peierls_mode: str = "cos",
        n_beta: int = 3,
        use_jastrow: bool = True,
        use_hd_backflow: bool = False,
        opt_imag_F: bool = True,
        F_tying_map: np.ndarray | None = None,
        F_tying_sign: np.ndarray | None = None,
        seed: int = 42,
    ):
        assert n_up == n_dn
        self.lattice = lattice
        self.N = lattice.n_sites
        self.n_up = int(n_up)
        self.n_dn = int(n_dn)
        self.n_p = int(n_up)
        self.n_bar = float(n_up + n_dn) / float(self.N)

        self.t_layers = (float(t_layers[0]), float(t_layers[1]))
        self.tp_layers = (float(tp_layers[0]), float(tp_layers[1]))
        self.U_layers = (float(U_layers[0]), float(U_layers[1]))
        self.V_layers = (float(V_layers[0]), float(V_layers[1]))
        self.eps_layers = (float(eps_layers[0]), float(eps_layers[1]))
        self.t_perp = float(t_perp)
        self.V_perp = float(V_perp)

        self.peierls_alpha = peierls_alpha
        self.peierls_q = tuple(float(x) for x in peierls_q)
        self.peierls_A0 = float(peierls_A0)
        self.peierls_mode = peierls_mode

        self.is_asymmetric = (
            abs(self.U_layers[0] - self.U_layers[1]) > 1e-12
            or abs(self.tp_layers[0] - self.tp_layers[1]) > 1e-12
            or abs(self.V_layers[0] - self.V_layers[1]) > 1e-12
            or abs(self.eps_layers[0] - self.eps_layers[1]) > 1e-12
        )
        self.n_g_params = 2 if self.is_asymmetric else 1
        self.use_h_L1 = self.is_asymmetric
        self.use_jastrow = use_jastrow
        self.use_hd_backflow = bool(use_hd_backflow)
        self.opt_imag_F = opt_imag_F
        self.rng = np.random.default_rng(seed)

        # Exact Gauss-Legendre SU(2) S=0 projection
        self.n_beta = int(n_beta)
        u_pts, w_pts = np.polynomial.legendre.leggauss(self.n_beta)
        betas = np.arccos(u_pts)
        self.n_sym = self.n_beta
        self.chi_sym = (0.5 * w_pts).astype(np.float64)
        self.branch_perm = np.tile(np.arange(self.N, dtype=np.int64), (self.n_sym, 1))
        self.branch_c = np.cos(0.5 * betas).astype(np.float64)
        self.branch_s = np.sin(0.5 * betas).astype(np.float64)

        self.site_layer = lattice.coords[:, 2].astype(np.int64)
        self.U_site = np.array([self.U_layers[int(z)] for z in self.site_layer], dtype=np.float64)
        self.eps_site = np.array([self.eps_layers[int(z)] for z in self.site_layer], dtype=np.float64)

        # Interaction V edges
        va, vb, vv = [], [], []
        for (a, b, _) in lattice.nn_bonds:
            val = self.V_layers[int(self.site_layer[a])]
            if abs(val) > 1e-15:
                va.append(a)
                vb.append(b)
                vv.append(val)
        if abs(self.V_perp) > 1e-15:
            for (a, b, _) in lattice.rung_bonds:
                va.append(a)
                vb.append(b)
                vv.append(self.V_perp)
        self.v_edge_a = np.array(va, dtype=np.int64)
        self.v_edge_b = np.array(vb, dtype=np.int64)
        self.v_edge_val = np.array(vv, dtype=np.float64)

        self.dist_class = lattice.jastrow_class
        self.n_dist_classes = lattice.n_jastrow_classes
        self.nn_nbrs = lattice.nn_nbrs
        self.nn_deg = lattice.nn_deg
        self.bond_a = np.array([a for a, _, _ in lattice.nn_bonds], dtype=np.int64)
        self.bond_b = np.array([b for _, b, _ in lattice.nn_bonds], dtype=np.int64)
        self.rung_a = np.array([a for a, _, _ in lattice.rung_bonds], dtype=np.int64)
        self.rung_b = np.array([b for _, b, _ in lattice.rung_bonds], dtype=np.int64)

        # Build complex Peierls hopping matrix, its exact A0-derivative dT/dA0, & CSR tables
        self.T_complex, self.dT_complex, self.N_w = self._build_complex_hopping()
        self.hop_nbrs, self.hop_amp, self.dhop_amp, self.hop_deg = self._complex_matrix_to_csr(
            self.T_complex, self.dT_complex
        )

        # Sublattice tying
        if F_tying_map is not None:
            self.F_tying_map = np.asarray(F_tying_map, dtype=np.int64)
            self.F_tying_sign = np.ones((self.N, self.N), dtype=np.float64) if F_tying_sign is None else np.asarray(F_tying_sign, dtype=np.float64)
            self.n_F_params = int(self.F_tying_map.max()) + 1
        else:
            self.F_tying_map = np.empty((0, 0), dtype=np.int64)
            self.F_tying_sign = np.empty((0, 0), dtype=np.float64)
            self.n_F_params = self.N * self.N

        # Holon-Doublon Backflow Jastrow antisymmetric phase classes
        self.hd_class, self.hd_sign, self.n_hd_classes = self._build_hd_classes()

        # Variational parameters
        self.g_params = np.array([0.8, 0.1] if self.is_asymmetric else [0.8], dtype=np.float64)
        self.h_L1 = 0.0
        self.v_jastrow = np.zeros(self.n_dist_classes, dtype=np.float64)
        self.phi_hd_params = np.zeros(self.n_hd_classes, dtype=np.float64)
        self.F = np.eye(self.N, dtype=np.complex128)
        self.F_tied = np.zeros(self.n_F_params, dtype=np.complex128)
        self._sync_F_from_raw(self.F)

        self.walkers_up = None
        self.walkers_dn = None

    def _build_hd_classes(self):
        """
        Antisymmetric Holon-Doublon Backflow Jastrow classes Phi_hd[i, j] = -Phi_hd[j, i]
        for current along peierls_alpha (odd in longitudinal displacement, even in transverse).
        """
        lat = self.lattice
        N = self.N
        lx, ly = lat.lx, lat.ly
        hd_class = np.full((N, N), -1, dtype=np.int64)
        hd_sign = np.zeros((N, N), dtype=np.float64)
        keys = {}
        for i in range(N):
            xi, yi, zi = int(lat.coords[i, 0]), int(lat.coords[i, 1]), int(lat.coords[i, 2])
            for j in range(N):
                if i == j:
                    continue
                xj, yj, zj = int(lat.coords[j, 0]), int(lat.coords[j, 1]), int(lat.coords[j, 2])
                if self.peierls_alpha == "x":
                    dl = (xj - xi) % lx
                    L_long = lx
                    dt = min((yj - yi) % ly, (yi - yj) % ly)
                else:
                    dl = (yj - yi) % ly
                    L_long = ly
                    dt = min((xj - xi) % lx, (xi - xj) % lx)
                if dl == 0 or 2 * dl == L_long:
                    continue
                if 2 * dl < L_long:
                    sgn = 1.0
                    adl = dl
                    za, zb = zi, zj
                else:
                    sgn = -1.0
                    adl = L_long - dl
                    za, zb = zj, zi
                if not self.is_asymmetric:
                    key = (0 if za == zb else 1, adl, dt)
                else:
                    key = (za, zb, adl, dt)
                if key not in keys:
                    keys[key] = len(keys)
                hd_class[i, j] = keys[key]
                hd_sign[i, j] = sgn
        return hd_class, hd_sign, len(keys)

    def _build_complex_hopping(self):
        lat = self.lattice
        ex, ey, ez = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[self.peierls_alpha]
        qx, qy, qz = self.peierls_q
        A0 = self.peierls_A0

        oriented = []
        for (i, j, ph, x, y, z, dx, dy, dz) in lat.nn_oriented:
            if abs(self.t_layers[z]) > 1e-15:
                oriented.append((i, j, -self.t_layers[z] * ph, x, y, z, dx, dy, dz))
        for (i, j, ph, x, y, z, dx, dy, dz) in lat.nnn_oriented:
            if abs(self.tp_layers[z]) > 1e-15:
                oriented.append((i, j, -self.tp_layers[z] * ph, x, y, z, dx, dy, dz))
        if abs(self.t_perp) > 1e-15:
            for (i, j, ph, x, y, z, dx, dy, dz) in lat.rung_oriented:
                oriented.append((i, j, -self.t_perp * ph, x, y, z, dx, dy, dz))

        T_c = np.zeros((self.N, self.N), dtype=np.complex128)
        dT_c = np.zeros((self.N, self.N), dtype=np.complex128)
        for (i, j, amp, xi, yi, zi, dx, dy, dz) in oriented:
            e_dot_del = ex * dx + ey * dy + ez * dz
            if abs(e_dot_del) > 1e-15:
                q_dot_mid = qx * (xi + 0.5 * dx) + qy * (yi + 0.5 * dy) + qz * (zi + 0.5 * dz)
                q_dot_del = qx * dx + qy * dy + qz * dz
                f_val = math.cos(q_dot_mid) if self.peierls_mode == "cos" else math.sin(q_dot_mid)
                tphi = e_dot_del * f_val * _sinc_rad(0.5 * q_dot_del)
                phi = A0 * tphi
                ep = complex(math.cos(phi), math.sin(phi))
                dep = 1j * tphi * ep
            else:
                ep = 1.0 + 0.0j
                dep = 0.0 + 0.0j
            T_c[i, j] += amp * ep
            T_c[j, i] += amp * ep.conjugate()
            dT_c[i, j] += amp * dep
            dT_c[j, i] += amp * dep.conjugate()

        coords = lat.coords
        phases = qx * coords[:, 0] + qy * coords[:, 1] + qz * coords[:, 2]
        N_w = float(np.sum(np.cos(phases) ** 2)) if self.peierls_mode == "cos" else float(np.sum(np.sin(phases) ** 2))
        return T_c, dT_c, N_w

    @staticmethod
    def _complex_matrix_to_csr(M: np.ndarray, dM: np.ndarray):
        N = M.shape[0]
        rows = []
        max_deg = 0
        for i in range(N):
            row = [(j, complex(M[i, j]), complex(dM[i, j]))
                   for j in range(N) if abs(M[i, j]) > 1e-14 or abs(dM[i, j]) > 1e-14]
            rows.append(row)
            max_deg = max(max_deg, len(row))
        max_deg = max(max_deg, 1)
        nbrs = np.full((N, max_deg), -1, dtype=np.int64)
        amp = np.zeros((N, max_deg), dtype=np.complex128)
        damp = np.zeros((N, max_deg), dtype=np.complex128)
        deg = np.zeros(N, dtype=np.int64)
        for i, row in enumerate(rows):
            deg[i] = len(row)
            for k, (j, v, dv) in enumerate(row):
                nbrs[i, k] = j
                amp[i, k] = v
                damp[i, k] = dv
        return nbrs, amp, damp, deg

    @property
    def n_params(self) -> int:
        p = self.n_g_params + (1 if self.use_h_L1 else 0)
        if self.use_jastrow:
            p += self.n_dist_classes
        if self.use_hd_backflow:
            p += self.n_hd_classes
        p += self.n_F_params * (2 if self.opt_imag_F else 1)
        return p

    def _sync_F_from_raw(self, F_raw: np.ndarray):
        F_raw = np.asarray(F_raw, dtype=np.complex128).copy()
        if self.F_tying_map.shape[0] == self.N:
            sums = np.zeros(self.n_F_params, dtype=np.complex128)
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
            F_new = np.zeros((self.N, self.N), dtype=np.complex128)
            mask = self.F_tying_map >= 0
            F_new[mask] = self.F_tying_sign[mask] * self.F_tied[self.F_tying_map[mask]]
            self.F = F_new
        else:
            self.F = self.F_tied.reshape(self.N, self.N)

    def set_F(self, F_init: np.ndarray):
        self._sync_F_from_raw(F_init)

    def get_params(self) -> np.ndarray:
        parts = [self.g_params.copy()]
        if self.use_h_L1:
            parts.append(np.array([self.h_L1], dtype=np.float64))
        if self.use_jastrow:
            parts.append(self.v_jastrow.copy())
        if self.use_hd_backflow:
            parts.append(self.phi_hd_params.copy())
        parts.append(self.F_tied.real.copy())
        if self.opt_imag_F:
            parts.append(self.F_tied.imag.copy())
        return np.concatenate(parts)

    def set_params(self, theta: np.ndarray):
        pos = 0
        self.g_params = theta[pos:pos + self.n_g_params].copy()
        pos += self.n_g_params
        if self.use_h_L1:
            self.h_L1 = float(theta[pos])
            pos += 1
        if self.use_jastrow:
            self.v_jastrow = theta[pos:pos + self.n_dist_classes].copy()
            pos += self.n_dist_classes
        if self.use_hd_backflow:
            self.phi_hd_params = theta[pos:pos + self.n_hd_classes].copy()
            pos += self.n_hd_classes
        f_re = theta[pos:pos + self.n_F_params].copy()
        pos += self.n_F_params
        if self.opt_imag_F:
            f_im = theta[pos:pos + self.n_F_params].copy()
            pos += self.n_F_params
            self.F_tied = f_re + 1j * f_im
        else:
            self.F_tied = f_re.astype(np.complex128)
        self._unpack_F_tied()

    def _site_corr_arrays(self):
        if self.n_g_params == 1:
            g_site = np.full(self.N, self.g_params[0], dtype=np.float64)
        else:
            g_site = np.where(self.site_layer == 0, self.g_params[0], self.g_params[1]).astype(np.float64)
        h_site = np.where(self.site_layer == 1, self.h_L1, 0.0).astype(np.float64) if self.use_h_L1 else np.zeros(self.N, dtype=np.float64)
        v_mat = np.zeros((self.N, self.N), dtype=np.float64)
        if self.use_jastrow:
            mask = self.dist_class >= 0
            v_mat[mask] = self.v_jastrow[self.dist_class[mask]]
        phi_hd = np.zeros((self.N, self.N), dtype=np.float64)
        if self.use_hd_backflow and self.n_hd_classes > 0:
            mask_hd = self.hd_class >= 0
            phi_hd[mask_hd] = self.hd_sign[mask_hd] * self.phi_hd_params[self.hd_class[mask_hd]]
        return g_site, h_site, v_mat, phi_hd

    def _build_X_sym(self) -> np.ndarray:
        N = self.N
        X_sym = np.zeros((self.n_sym, 2 * N, 2 * N), dtype=np.complex128)
        FA = 0.5 * (self.F - self.F.T)
        for g in range(self.n_sym):
            c = self.branch_c[g]
            s = self.branch_s[g]
            ud = (c * c) * self.F + (s * s) * self.F.T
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
                self.walkers_up[c] = self.rng.permutation(self.N)[:self.n_p]
                self.walkers_dn[c] = self.rng.permutation(self.N)[:self.n_p]

    def evaluate_psi(self, r_up: np.ndarray, r_dn: np.ndarray) -> complex:
        """Exact complex scalar amplitude Psi(r_up, r_dn) for ED unit tests."""
        X_sym = self._build_X_sym()
        g_site, h_site, v_mat, phi_hd = self._site_corr_arrays()
        n_up_occ = np.zeros(self.N, dtype=np.int64)
        n_dn_occ = np.zeros(self.N, dtype=np.int64)
        n_up_occ[r_up] = 1
        n_dn_occ[r_dn] = 1
        lc = _c_log_corr_full(n_up_occ, n_dn_occ, self.n_bar, g_site, h_site, v_mat)
        th = _c_hd_phase_full(n_up_occ, n_dn_occ, phi_hd) if self.use_hd_backflow else 0.0
        idx = np.concatenate([r_up, r_dn + self.N]).astype(np.int64)
        ne = 2 * self.n_p
        tot = 0.0 + 0.0j
        for g in range(self.n_sym):
            Xg = X_sym[g][np.ix_(idx, idx)]
            ph, lp = _c_pfaffian_slog(Xg)
            if abs(ph) > 0.5:
                tot += self.chi_sym[g] * ph * math.exp(lp)
        return tot * math.exp(lc) * complex(math.cos(th), math.sin(th))

    def sr_step(
        self,
        n_chains: int = 8,
        n_samples_per_chain: int = 65,
        burn_in_sweeps: int = 4,
        thin_factor: float = 0.8,
        lr: float = 0.06,
        diag_shift: float = 2e-2,
        max_fs_norm: float = 0.08,
    ) -> dict:
        t0 = time.perf_counter()
        self._ensure_walkers(n_chains)
        X_sym = self._build_X_sym()
        g_site, h_site, v_mat, phi_hd = self._site_corr_arrays()
        has_hd = bool(self.use_hd_backflow and np.any(np.abs(phi_hd) > 1e-15))
        n_par = self.n_params
        thin_steps = max(int(round(thin_factor * 2 * self.n_p)), 6)

        E_all = np.empty((n_chains, n_samples_per_chain), dtype=np.complex128)
        O_all = np.empty((n_chains, n_samples_per_chain, n_par), dtype=np.complex128)
        up_end = np.empty_like(self.walkers_up)
        dn_end = np.empty_like(self.walkers_dn)
        seeds = self.rng.integers(1, (1 << 62) - 1, size=n_chains, dtype=np.uint64)

        def _run(c):
            _c_sr_sample_one_chain(
                self.walkers_up[c], self.walkers_dn[c], self.N, self.n_bar,
                X_sym, self.chi_sym, self.branch_perm, self.branch_c, self.branch_s,
                g_site, h_site, v_mat, phi_hd, has_hd,
                self.site_layer, self.n_g_params, self.use_h_L1,
                self.dist_class, self.n_dist_classes, self.use_jastrow,
                self.hd_class, self.hd_sign, self.n_hd_classes, self.use_hd_backflow,
                self.F_tying_map, self.F_tying_sign, self.n_F_params, self.opt_imag_F,
                self.nn_nbrs, self.nn_deg,
                self.hop_nbrs, self.hop_amp, self.hop_deg,
                self.U_site, self.eps_site, self.v_edge_a, self.v_edge_b, self.v_edge_val,
                burn_in_sweeps, n_samples_per_chain, thin_steps, seeds[c],
                E_all[c], O_all[c], up_end[c], dn_end[c],
            )

        if not _c_sr_sample_one_chain.signatures:
            _run(0)
            futs = [_EXECUTOR.submit(_run, c) for c in range(1, n_chains)]
        else:
            futs = [_EXECUTOR.submit(_run, c) for c in range(n_chains)]
        for f in futs:
            f.result()

        self.walkers_up = up_end
        self.walkers_dn = dn_end

        E_flat = E_all.ravel()
        O_flat = O_all.reshape(-1, n_par)
        E_mean = complex(np.mean(E_flat))
        chain_re = np.mean(E_all.real, axis=1)
        E_err = float(np.std(chain_re, ddof=1) / math.sqrt(n_chains)) if n_chains > 1 else 0.0
        E_var = float(np.mean(np.abs(E_flat - E_mean) ** 2))

        O_mean = np.mean(O_flat, axis=0)
        dO = O_flat - O_mean[None, :]
        dE = E_flat - E_mean
        M_tot = float(len(E_flat))

        # Exact real-parameter holomorphic SR:
        # F_vec = -Re(<dO^* dE>),   S_mat = Re(<dO^* dO^T>)
        F_vec = -np.real((dO.conj().T @ dE) / M_tot)
        S_mat = np.real((dO.conj().T @ dO) / M_tot)

        S_diag = np.diag(S_mat)
        S_reg = S_mat + np.diag(diag_shift * np.maximum(S_diag, 1e-2)) + 1e-4 * np.eye(n_par)
        try:
            c_fac, lower = cho_factor(S_reg)
            delta = cho_solve((c_fac, lower), F_vec)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(S_reg, F_vec, rcond=1e-6)[0]

        fs_sq = float(delta @ (S_mat @ delta))
        fs_norm = math.sqrt(max(fs_sq, 0.0))
        step_vec = lr * delta
        if lr * fs_norm > max_fs_norm and fs_norm > 1e-12:
            step_vec *= (max_fs_norm / (lr * fs_norm))

        theta = self.get_params() + step_vec
        theta[:self.n_g_params] = np.clip(theta[:self.n_g_params], -1.0, 5.0)
        self.set_params(theta)

        # Gauge-normalize complex F_tied to unit RMS (and fix global phase by largest entry)
        rms = float(np.sqrt(np.mean(np.abs(self.F_tied) ** 2)))
        if rms > 1e-8:
            self.F_tied /= rms
            self._unpack_F_tied()

        return {
            "E_per_site": float(E_mean.real) / self.N,
            "E_imag_per_site": float(E_mean.imag) / self.N,
            "E_err": E_err / self.N,
            "E_var_per_site": E_var / self.N,
            "fs_norm": fs_norm,
            "elapsed": time.perf_counter() - t0,
        }

    def optimize(
        self,
        n_steps: int = 40,
        n_chains: int = 8,
        n_samples_per_chain: int = 65,
        burn_in_sweeps: int = 4,
        lr_start: float = 0.08,
        lr_end: float = 0.015,
        diag_start: float = 3e-2,
        diag_end: float = 4e-3,
        max_fs_norm: float = 0.08,
        print_every: int = 10,
        avg_last: int = 8,
    ):
        hist = []
        tail_thetas = []
        for step in range(n_steps):
            frac = step / max(n_steps - 1, 1)
            lr = lr_start * ((lr_end / lr_start) ** frac)
            diag = diag_start * ((diag_end / diag_start) ** frac)
            info = self.sr_step(
                n_chains=n_chains, n_samples_per_chain=n_samples_per_chain,
                burn_in_sweeps=burn_in_sweeps if step > 0 else max(burn_in_sweeps, 10),
                lr=lr, diag_shift=diag, max_fs_norm=max_fs_norm,
            )
            hist.append(info)
            if step >= n_steps - avg_last:
                tail_thetas.append(self.get_params())
            if print_every > 0 and (step % print_every == 0 or step == n_steps - 1):
                print(
                    f"  step {step:3d}/{n_steps} | E/N = {info['E_per_site']:.6f} +/- {info['E_err']:.6f} "
                    f"(Im={info['E_imag_per_site']:+.1e}) | var/N = {info['E_var_per_site']:.4f} | {info['elapsed']:.2f}s",
                    flush=True,
                )

        if len(tail_thetas) > 0:
            # Complex phase-align F_tied to final step before Polyak averaging
            n_f = self.n_F_params
            ref = tail_thetas[-1]
            f_start = len(ref) - (2 * n_f if self.opt_imag_F else n_f)
            f_ref = (ref[f_start:f_start + n_f] + 1j * ref[f_start + n_f:]) if self.opt_imag_F else ref[f_start:]
            aligned = []
            for th in tail_thetas:
                th_c = th.copy()
                f_cur = (th_c[f_start:f_start + n_f] + 1j * th_c[f_start + n_f:]) if self.opt_imag_F else th_c[f_start:]
                ov = complex(np.vdot(f_cur, f_ref))
                if abs(ov) > 1e-12:
                    f_cur = f_cur * (ov / abs(ov))
                    th_c[f_start:f_start + n_f] = f_cur.real
                    if self.opt_imag_F:
                        th_c[f_start + n_f:] = f_cur.imag
                aligned.append(th_c)
            self.set_params(np.mean(aligned, axis=0))
        return hist

    def measure_observables(
        self,
        n_chains: int = 12,
        n_samples_per_chain: int = 140,
        burn_in_sweeps: int = 10,
        thin_factor: float = 1.1,
        compute_pairing: bool = True,
    ) -> dict:
        self._ensure_walkers(n_chains)
        X_sym = self._build_X_sym()
        g_site, h_site, v_mat, phi_hd = self._site_corr_arrays()
        has_hd = bool(self.use_hd_backflow and np.any(np.abs(phi_hd) > 1e-15))
        N = self.N
        n_bonds = len(self.bond_a)
        n_rungs = len(self.rung_a)
        thin_steps = max(int(round(thin_factor * 2 * self.n_p)), 10)

        E_c = np.empty((n_chains, n_samples_per_chain), dtype=np.complex128)
        dH_c = np.empty((n_chains, n_samples_per_chain, 4), dtype=np.float64)
        n_site_c = np.empty((n_chains, N), dtype=np.float64)
        docc_c = np.empty((n_chains, N), dtype=np.float64)
        rung_ss_c = np.empty((n_chains, max(n_rungs, 1)), dtype=np.float64)
        phi_c = np.empty((n_chains, max(n_bonds, 1), max(n_bonds, 1)), dtype=np.float64)
        phi_r_c = np.empty((n_chains, max(n_rungs, 1), max(n_rungs, 1)), dtype=np.float64)
        up_end = np.empty_like(self.walkers_up)
        dn_end = np.empty_like(self.walkers_dn)
        seeds = self.rng.integers(1, (1 << 62) - 1, size=n_chains, dtype=np.uint64)

        def _run(c):
            _c_measure_obs_one_chain(
                self.walkers_up[c], self.walkers_dn[c], N, self.n_bar,
                X_sym, self.chi_sym, g_site, h_site, v_mat, phi_hd, has_hd,
                self.site_layer,
                self.nn_nbrs, self.nn_deg,
                self.bond_a, self.bond_b, self.rung_a, self.rung_b,
                self.hop_nbrs, self.hop_amp, self.dhop_amp, self.hop_deg,
                self.U_site, self.eps_site, self.v_edge_a, self.v_edge_b, self.v_edge_val,
                burn_in_sweeps, n_samples_per_chain, thin_steps,
                compute_pairing, seeds[c],
                E_c[c], dH_c[c], n_site_c[c], docc_c[c], rung_ss_c[c], phi_c[c], phi_r_c[c],
                up_end[c], dn_end[c],
            )

        if not _c_measure_obs_one_chain.signatures:
            _run(0)
            futs = [_EXECUTOR.submit(_run, c) for c in range(1, n_chains)]
        else:
            futs = [_EXECUTOR.submit(_run, c) for c in range(n_chains)]
        for f in futs:
            f.result()

        self.walkers_up = up_end
        self.walkers_dn = dn_end

        e_ch = np.mean(E_c.real, axis=1)
        e_im_ch = np.mean(E_c.imag, axis=1)
        n_plane = self.lattice.n_plane
        n_L0_ch = np.mean(n_site_c[:, :n_plane], axis=1)
        n_L1_ch = np.mean(n_site_c[:, n_plane:], axis=1)
        d_L0_ch = np.mean(docc_c[:, :n_plane], axis=1)
        d_L1_ch = np.mean(docc_c[:, n_plane:], axis=1)
        rg_ch = np.mean(rung_ss_c[:, :n_rungs], axis=1)

        res = {
            "E_total": float(np.mean(e_ch)),
            "E_total_err": float(np.std(e_ch, ddof=1) / math.sqrt(n_chains)),
            "E_per_site": float(np.mean(e_ch)) / N,
            "E_per_site_err": float(np.std(e_ch, ddof=1) / math.sqrt(n_chains)) / N,
            "E_imag_per_site": float(np.mean(e_im_ch)) / N,
            "E_var_per_site": float(np.mean(np.abs(E_c - np.mean(E_c)) ** 2)) / N,
            "n_L0": float(np.mean(n_L0_ch)),
            "n_L1": float(np.mean(n_L1_ch)),
            "docc_L0": float(np.mean(d_L0_ch)),
            "docc_L1": float(np.mean(d_L1_ch)),
            "rung_S_dot_S": float(np.mean(rg_ch)),
            "rung_S_dot_S_err": float(np.std(rg_ch, ddof=1) / math.sqrt(n_chains)),
        }

        # Exact layer-resolved Hellmann-Feynman Meissner current:
        #   dE/dA0 = <Psi(A0)| dH/dA0 |Psi(A0)> = N_w * A0 * (D_s^HF / pi)
        # Split into diamagnetic K_dia (Re dT) and paramagnetic backflow Lambda_para (-Im dT).
        dH_ch = np.mean(dH_c, axis=1)  # (n_chains, 4): [dia0, dia1, para0, para1]
        if abs(self.peierls_A0) > 1e-12 and self.N_w > 1e-12:
            denom_tot = self.N_w * self.peierls_A0
            denom_lay = 0.5 * self.N_w * self.peierls_A0
            k0_ch = dH_ch[:, 0] / denom_lay
            k1_ch = dH_ch[:, 1] / denom_lay
            p0_ch = -dH_ch[:, 2] / denom_lay
            p1_ch = -dH_ch[:, 3] / denom_lay
            ds0_ch = k0_ch - p0_ch
            ds1_ch = k1_ch - p1_ch
            kt_ch = (dH_ch[:, 0] + dH_ch[:, 1]) / denom_tot
            pt_ch = -(dH_ch[:, 2] + dH_ch[:, 3]) / denom_tot
            dst_ch = kt_ch - pt_ch
            inv_sq = 1.0 / math.sqrt(n_chains)
            res.update({
                "K_dia_HF": float(np.mean(kt_ch)),
                "K_dia_HF_err": float(np.std(kt_ch, ddof=1) * inv_sq),
                "K_dia_L0": float(np.mean(k0_ch)),
                "K_dia_L0_err": float(np.std(k0_ch, ddof=1) * inv_sq),
                "K_dia_L1": float(np.mean(k1_ch)),
                "K_dia_L1_err": float(np.std(k1_ch, ddof=1) * inv_sq),
                "Lambda_para_HF": float(np.mean(pt_ch)),
                "Lambda_para_HF_err": float(np.std(pt_ch, ddof=1) * inv_sq),
                "Lambda_para_L0": float(np.mean(p0_ch)),
                "Lambda_para_L0_err": float(np.std(p0_ch, ddof=1) * inv_sq),
                "Lambda_para_L1": float(np.mean(p1_ch)),
                "Lambda_para_L1_err": float(np.std(p1_ch, ddof=1) * inv_sq),
                "Ds_HF_over_pi": float(np.mean(dst_ch)),
                "Ds_HF_over_pi_err": float(np.std(dst_ch, ddof=1) * inv_sq),
                "Ds_HF_L0_over_pi": float(np.mean(ds0_ch)),
                "Ds_HF_L0_over_pi_err": float(np.std(ds0_ch, ddof=1) * inv_sq),
                "Ds_HF_L1_over_pi": float(np.mean(ds1_ch)),
                "Ds_HF_L1_over_pi_err": float(np.std(ds1_ch, ddof=1) * inv_sq),
            })

        if compute_pairing:
            bond_idx = {}
            for idx_b, (a, b, _) in enumerate(self.lattice.nn_bonds):
                bond_idx[(a, b)] = idx_b
                bond_idx[(b, a)] = idx_b
            P_d_c = np.zeros((n_chains, N, N), dtype=np.float64)
            for i in range(N):
                for j in range(N):
                    acc = np.zeros(n_chains, dtype=np.float64)
                    for ni, si in self.lattice.site_dwave[i]:
                        bi = bond_idx[(i, ni)]
                        for nj, sj in self.lattice.site_dwave[j]:
                            bj = bond_idx[(j, nj)]
                            acc += (si * sj) * phi_c[:, bi, bj]
                    P_d_c[:, i, j] = 0.25 * acc

            def _layer_pd(za, zb):
                dp = {}
                for i in range(za * n_plane, (za + 1) * n_plane):
                    for j in range(zb * n_plane, (zb + 1) * n_plane):
                        r = str(round(math.sqrt(self.lattice.dist_sq[i, j]), 6))
                        dp.setdefault(r, []).append((i, j))
                m_d, e_d = {}, {}
                for r, pairs in sorted(dp.items(), key=lambda x: float(x[0])):
                    vals = np.mean([P_d_c[:, i, j] for i, j in pairs], axis=0)
                    m_d[r] = float(np.mean(vals))
                    e_d[r] = float(np.std(vals, ddof=1) / math.sqrt(n_chains))
                return m_d, e_d

            pd0, pd0_e = _layer_pd(0, 0)
            pd1, pd1_e = _layer_pd(1, 1)
            pd01, pd01_e = _layer_pd(0, 1)

            dp_r = {}
            for u in range(n_rungs):
                i0 = int(self.rung_a[u])
                for v in range(n_rungs):
                    j0 = int(self.rung_a[v])
                    r = str(round(math.sqrt(self.lattice.dist_sq[i0, j0]), 6))
                    dp_r.setdefault(r, []).append((u, v))
            pp, pp_e = {}, {}
            for r, pairs in sorted(dp_r.items(), key=lambda x: float(x[0])):
                vals = np.mean([phi_r_c[:, u, v] for u, v in pairs], axis=0)
                pp[r] = float(np.mean(vals))
                pp_e[r] = float(np.std(vals, ddof=1) / math.sqrt(n_chains))

            rmax_k = sorted(pd0.keys(), key=lambda s: float(s))[-1]
            res.update({
                "rmax": float(rmax_k),
                "Pd_L0_rmax": pd0[rmax_k], "Pd_L0_rmax_err": pd0_e[rmax_k],
                "Pd_L1_rmax": pd1[rmax_k], "Pd_L1_rmax_err": pd1_e[rmax_k],
                "Pd_L01_rmax": pd01[rmax_k], "Pd_L01_rmax_err": pd01_e[rmax_k],
                "P_perp_rmax": pp[rmax_k], "P_perp_rmax_err": pp_e[rmax_k],
                "Pd_L0_by_r": pd0, "Pd_L1_by_r": pd1, "P_perp_by_r": pp,
            })

        return res
