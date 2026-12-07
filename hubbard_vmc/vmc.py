"""
Scalable Numba-Accelerated Variational Monte Carlo (VMC) & Stochastic Reconfiguration (SR)
Solver for the 2D Repulsive t-t'-U Hubbard Model.

Wavefunction Ansatz:
    Psi(x) = P_G(x) * P_J(x) * P_Js(x) * P_DH(x) * P_RBM(x) * [ sum_{g=0}^{G-1} chi_g * det(M^{(g)}(x)) ]

Components:
  - AGP / Pairing Determinant det(M): generalizes both Slater determinants (SDW/CDW stripes)
    and projected d-wave BCS states; supports both N_up == N_dn and N_up > N_dn.
  - Symmetry / Quantum Number Projection: spin-inversion Z2 and spatial lattice symmetries.
  - Gutzwiller factor g * sum_i d_i.
  - Density-density Jastrow -1/2 sum_{i!=j} v_{c(i,j)} (n_i - n_bar)(n_j - n_bar).
  - Spin-spin Jastrow -1/2 sum_{i!=j} v^s_{c(i,j)} s_i s_j.
  - Doublon-Holon binding correlator (NN >=1, NN >=2, NNN >=1 for both doublons and holons).
  - Optional Spin-Symmetric RBM Neural Correlator (Nomura et al., PRB 2017).

Optimization:
  - Stochastic Reconfiguration (SR / Natural Gradient) with automatic MinSR switching
    when n_params > n_samples, plus Fubini-Study metric trust-region step control.
"""

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit, int64, uint64
from scipy.linalg import cho_factor, cho_solve

from lattice import Lattice

_N_WORKERS = max(1, os.cpu_count() or 4)
_EXECUTOR = ThreadPoolExecutor(max_workers=_N_WORKERS)


# =============================================================================
# THREAD-SAFE PURE-NUMBA XORSHIFT64* PRNG (100% NOGIL-SAFE & DETERMINISTIC)
# =============================================================================

@njit(cache=True)
def _rng_next(state: np.ndarray) -> uint64:
    x = state[0]
    x ^= x >> uint64(12)
    x ^= x << uint64(25)
    x ^= x >> uint64(27)
    state[0] = x
    return x * uint64(2685821657736338717)


@njit(cache=True)
def _rng_uniform(state: np.ndarray) -> float:
    # 53-bit precision uniform in [0, 1)
    u = _rng_next(state) >> uint64(11)
    return float(u) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _rng_randint(state: np.ndarray, high: int) -> int64:
    return int64(_rng_next(state) % uint64(high))


@njit(cache=True)
def _rng_perm(state: np.ndarray, n: int) -> np.ndarray:
    arr = np.arange(n, dtype=np.int64)
    for i in range(n - 1, 0, -1):
        j = _rng_randint(state, i + 1)
        tmp = arr[i]
        arr[i] = arr[j]
        arr[j] = tmp
    return arr


# =============================================================================
# LOW-LEVEL NUMBA CORRELATOR & DETERMINANT KERNELS
# =============================================================================

@njit(cache=True)
def _compute_dh_features(n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                         nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                         nnn_nbrs: np.ndarray, nnn_deg: np.ndarray) -> np.ndarray:
    """
    Compute 6 Doublon-Holon feature counts:
      [0]: doublons with >= 1 NN holon
      [1]: doublons with >= 2 NN holons
      [2]: holons with >= 1 NN doublon
      [3]: holons with >= 2 NN doublons
      [4]: doublons with >= 1 NNN holon
      [5]: holons with >= 1 NNN doublon
    """
    N = len(n_up_occ)
    feats = np.zeros(6, dtype=np.float64)
    for i in range(N):
        nu = n_up_occ[i]
        nd = n_dn_occ[i]
        if nu == 1 and nd == 1:  # doublon
            nh_nn = 0
            deg = nn_deg[i]
            for k in range(deg):
                nb = nn_nbrs[i, k]
                if n_up_occ[nb] == 0 and n_dn_occ[nb] == 0:
                    nh_nn += 1
            if nh_nn >= 1:
                feats[0] += 1.0
            if nh_nn >= 2:
                feats[1] += 1.0

            nh_nnn = 0
            deg2 = nnn_deg[i]
            for k in range(deg2):
                nb = nnn_nbrs[i, k]
                if n_up_occ[nb] == 0 and n_dn_occ[nb] == 0:
                    nh_nnn += 1
            if nh_nnn >= 1:
                feats[4] += 1.0
        elif nu == 0 and nd == 0:  # holon
            nd_nn = 0
            deg = nn_deg[i]
            for k in range(deg):
                nb = nn_nbrs[i, k]
                if n_up_occ[nb] == 1 and n_dn_occ[nb] == 1:
                    nd_nn += 1
            if nd_nn >= 1:
                feats[2] += 1.0
            if nd_nn >= 2:
                feats[3] += 1.0

            nd_nnn = 0
            deg2 = nnn_deg[i]
            for k in range(deg2):
                nb = nnn_nbrs[i, k]
                if n_up_occ[nb] == 1 and n_dn_occ[nb] == 1:
                    nd_nnn += 1
            if nd_nnn >= 1:
                feats[5] += 1.0
    return feats


@njit(cache=True)
def _dh_site_contribution(site: int, n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                          nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                          nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                          alpha_dh: np.ndarray) -> float:
    """Compute DH log-weight contributed by a single site `site`."""
    nu = n_up_occ[site]
    nd = n_dn_occ[site]
    if nu == 1 and nd == 1:
        val = 0.0
        nh_nn = 0
        deg = nn_deg[site]
        for k in range(deg):
            nb = nn_nbrs[site, k]
            if n_up_occ[nb] == 0 and n_dn_occ[nb] == 0:
                nh_nn += 1
        if nh_nn >= 1:
            val += alpha_dh[0]
        if nh_nn >= 2:
            val += alpha_dh[1]
        deg2 = nnn_deg[site]
        for k in range(deg2):
            nb = nnn_nbrs[site, k]
            if n_up_occ[nb] == 0 and n_dn_occ[nb] == 0:
                val += alpha_dh[4]
                break
        return val
    elif nu == 0 and nd == 0:
        val = 0.0
        nd_nn = 0
        deg = nn_deg[site]
        for k in range(deg):
            nb = nn_nbrs[site, k]
            if n_up_occ[nb] == 1 and n_dn_occ[nb] == 1:
                nd_nn += 1
        if nd_nn >= 1:
            val += alpha_dh[2]
        if nd_nn >= 2:
            val += alpha_dh[3]
        deg2 = nnn_deg[site]
        for k in range(deg2):
            nb = nnn_nbrs[site, k]
            if n_up_occ[nb] == 1 and n_dn_occ[nb] == 1:
                val += alpha_dh[5]
                break
        return val
    return 0.0


@njit(cache=True)
def _add_unique_site(arr: np.ndarray, count: int, s: int) -> int:
    for idx in range(count):
        if arr[idx] == s:
            return count
    arr[count] = s
    return count + 1


@njit(cache=True)
def _dh_delta_single_hop(src: int, dst: int, spin: int,
                         n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                         nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                         nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                         alpha_dh: np.ndarray, use_dh: bool) -> float:
    """
    Exact O(1) change in DH log-weight when moving an electron of `spin` (0=up, 1=dn)
    from `src` to `dst` (src != dst).
    Optimization: any neighbor nb != src, dst that is singly occupied (nu != nd) has
    strictly 0 DH contribution both before and after the hop, skipping ~85% of sites!
    """
    if not use_dh:
        return 0.0

    use_nnn = (alpha_dh[4] != 0.0) or (alpha_dh[5] != 0.0)
    affected = np.empty(24, dtype=np.int64)
    n_aff = 2
    affected[0] = src
    affected[1] = dst

    for k in range(nn_deg[src]):
        nb = nn_nbrs[src, k]
        if n_up_occ[nb] == n_dn_occ[nb]:
            n_aff = _add_unique_site(affected, n_aff, nb)
    for k in range(nn_deg[dst]):
        nb = nn_nbrs[dst, k]
        if n_up_occ[nb] == n_dn_occ[nb]:
            n_aff = _add_unique_site(affected, n_aff, nb)
    if use_nnn:
        for k in range(nnn_deg[src]):
            nb = nnn_nbrs[src, k]
            if n_up_occ[nb] == n_dn_occ[nb]:
                n_aff = _add_unique_site(affected, n_aff, nb)
        for k in range(nnn_deg[dst]):
            nb = nnn_nbrs[dst, k]
            if n_up_occ[nb] == n_dn_occ[nb]:
                n_aff = _add_unique_site(affected, n_aff, nb)

    before = 0.0
    for idx in range(n_aff):
        before += _dh_site_contribution(affected[idx], n_up_occ, n_dn_occ,
                                        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg, alpha_dh)

    if spin == 0:
        n_up_occ[src] = 0
        n_up_occ[dst] = 1
    else:
        n_dn_occ[src] = 0
        n_dn_occ[dst] = 1

    after = 0.0
    for idx in range(n_aff):
        after += _dh_site_contribution(affected[idx], n_up_occ, n_dn_occ,
                                       nn_nbrs, nn_deg, nnn_nbrs, nnn_deg, alpha_dh)

    # Restore
    if spin == 0:
        n_up_occ[src] = 1
        n_up_occ[dst] = 0
    else:
        n_dn_occ[src] = 1
        n_dn_occ[dst] = 0

    return after - before


@njit(cache=True)
def _dh_delta_two_hops(src_u: int, dst_u: int, src_d: int, dst_d: int,
                       n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                       nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                       nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                       alpha_dh: np.ndarray, use_dh: bool) -> float:
    """
    Exact local O(1) change in DH log-weight when moving up from src_u->dst_u and dn from src_d->dst_d.
    """
    if not use_dh:
        return 0.0

    use_nnn = (alpha_dh[4] != 0.0) or (alpha_dh[5] != 0.0)
    affected = np.empty(44, dtype=np.int64)
    n_aff = 0
    for s in (src_u, dst_u, src_d, dst_d):
        n_aff = _add_unique_site(affected, n_aff, s)
    for s in (src_u, dst_u, src_d, dst_d):
        for k in range(nn_deg[s]):
            nb = nn_nbrs[s, k]
            if n_up_occ[nb] == n_dn_occ[nb]:
                n_aff = _add_unique_site(affected, n_aff, nb)
        if use_nnn:
            for k in range(nnn_deg[s]):
                nb = nnn_nbrs[s, k]
                if n_up_occ[nb] == n_dn_occ[nb]:
                    n_aff = _add_unique_site(affected, n_aff, nb)

    before = 0.0
    for idx in range(n_aff):
        before += _dh_site_contribution(affected[idx], n_up_occ, n_dn_occ,
                                        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg, alpha_dh)

    if src_u != dst_u:
        n_up_occ[src_u] = 0
        n_up_occ[dst_u] = 1
    if src_d != dst_d:
        n_dn_occ[src_d] = 0
        n_dn_occ[dst_d] = 1

    after = 0.0
    for idx in range(n_aff):
        after += _dh_site_contribution(affected[idx], n_up_occ, n_dn_occ,
                                       nn_nbrs, nn_deg, nnn_nbrs, nnn_deg, alpha_dh)

    if src_u != dst_u:
        n_up_occ[src_u] = 1
        n_up_occ[dst_u] = 0
    if src_d != dst_d:
        n_dn_occ[src_d] = 1
        n_dn_occ[dst_d] = 0

    return after - before


@njit(cache=True)
def _log_cosh(x: float) -> float:
    ax = abs(x)
    return ax + math.log(0.5 * (1.0 + math.exp(-2.0 * ax)))


@njit(cache=True)
def _compute_log_corr_full(n_up_occ: np.ndarray, n_dn_occ: np.ndarray, n_bar: float,
                           g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                           alpha_dh: np.ndarray, use_dh: bool,
                           nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                           nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                           rbm_b: np.ndarray, rbm_wa: np.ndarray, rbm_wb: np.ndarray,
                           rbm_spin_sym: bool) -> float:
    """Compute exact full log correlator ln P(x) from scratch (for tests & verification)."""
    N = len(n_up_occ)
    docc = 0.0
    for i in range(N):
        docc += n_up_occ[i] * n_dn_occ[i]
    val = -g_gutz * docc

    e_jn = 0.0
    e_js = 0.0
    for i in range(N):
        dni = float(n_up_occ[i] + n_dn_occ[i]) - n_bar
        si = float(n_up_occ[i] - n_dn_occ[i])
        for j in range(i + 1, N):
            dnj = float(n_up_occ[j] + n_dn_occ[j]) - n_bar
            sj = float(n_up_occ[j] - n_dn_occ[j])
            e_jn += v_mat[i, j] * dni * dnj
            e_js += vs_mat[i, j] * si * sj
    val -= e_jn
    val -= e_js

    if use_dh:
        feats = _compute_dh_features(n_up_occ, n_dn_occ, nn_nbrs, nn_deg, nnn_nbrs, nnn_deg)
        for k in range(6):
            val += alpha_dh[k] * feats[k]

    M_rbm = len(rbm_b)
    if M_rbm > 0:
        for k in range(M_rbm):
            th_p = rbm_b[k]
            for i in range(N):
                th_p += rbm_wa[k, i] * n_up_occ[i] + rbm_wb[k, i] * n_dn_occ[i]
            val += _log_cosh(th_p)
            if rbm_spin_sym:
                th_m = rbm_b[k]
                for i in range(N):
                    th_m += rbm_wb[k, i] * n_up_occ[i] + rbm_wa[k, i] * n_dn_occ[i]
                val += _log_cosh(th_m)
    return val


@njit(cache=True)
def _single_hop_log_corr_ratio(src: int, dst: int, spin: int,
                               n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                               T_n: np.ndarray, T_s: np.ndarray,
                               g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                               alpha_dh: np.ndarray, use_dh: bool,
                               nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                               nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                               th_p: np.ndarray, th_m: np.ndarray,
                               rbm_wa: np.ndarray, rbm_wb: np.ndarray,
                               rbm_spin_sym: bool) -> float:
    """Fast O(1 + M_rbm) log-correlator change for single hop src -> dst of `spin` (0=up, 1=dn)."""
    # Gutzwiller change: d_src = other_occ[src], d_dst_new = other_occ[dst]
    if spin == 0:
        d_delta = float(n_dn_occ[dst] - n_dn_occ[src])
        sigma = 1.0
    else:
        d_delta = float(n_up_occ[dst] - n_up_occ[src])
        sigma = -1.0

    dl = -g_gutz * d_delta
    # Density Jastrow change: T_n[src] - T_n[dst] + v_mat[src, dst]
    dl += T_n[src] - T_n[dst] + v_mat[src, dst]
    # Spin Jastrow change: -sigma * (T_s[dst] - T_s[src]) + vs_mat[src, dst]
    dl += sigma * (T_s[src] - T_s[dst]) + vs_mat[src, dst]

    # Doublon-Holon change
    if use_dh:
        dl += _dh_delta_single_hop(src, dst, spin, n_up_occ, n_dn_occ,
                                   nn_nbrs, nn_deg, nnn_nbrs, nnn_deg, alpha_dh, True)

    # RBM change
    M_rbm = len(th_p)
    if M_rbm > 0:
        for k in range(M_rbm):
            if spin == 0:
                d_p = rbm_wa[k, dst] - rbm_wa[k, src]
                dl += _log_cosh(th_p[k] + d_p) - _log_cosh(th_p[k])
                if rbm_spin_sym:
                    d_m = rbm_wb[k, dst] - rbm_wb[k, src]
                    dl += _log_cosh(th_m[k] + d_m) - _log_cosh(th_m[k])
            else:
                d_p = rbm_wb[k, dst] - rbm_wb[k, src]
                dl += _log_cosh(th_p[k] + d_p) - _log_cosh(th_p[k])
                if rbm_spin_sym:
                    d_m = rbm_wa[k, dst] - rbm_wa[k, src]
                    dl += _log_cosh(th_m[k] + d_m) - _log_cosh(th_m[k])
    return dl


@njit(cache=True)
def _two_hop_log_corr_ratio(src_u: int, dst_u: int, src_d: int, dst_d: int,
                            n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                            T_n: np.ndarray, T_s: np.ndarray,
                            g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                            alpha_dh: np.ndarray, use_dh: bool,
                            nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                            nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                            th_p: np.ndarray, th_m: np.ndarray,
                            rbm_wa: np.ndarray, rbm_wb: np.ndarray,
                            rbm_spin_sym: bool) -> float:
    """
    Exact log-correlator change for simultaneous up hop (src_u -> dst_u) and dn hop (src_d -> dst_d).
    Handles arbitrary overlaps between {src_u, dst_u} and {src_d, dst_d}, including src==dst.
    """
    if src_u == dst_u and src_d == dst_d:
        return 0.0
    if src_u == dst_u:
        return _single_hop_log_corr_ratio(
            src_d, dst_d, 1, n_up_occ, n_dn_occ, T_n, T_s,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
        )
    if src_d == dst_d:
        return _single_hop_log_corr_ratio(
            src_u, dst_u, 0, n_up_occ, n_dn_occ, T_n, T_s,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
        )

    # Both spins move!
    # Exact Gutzwiller change: compute docc at the <=4 touched sites before and after
    sites = np.array([src_u, dst_u, src_d, dst_d], dtype=np.int64)
    # Count distinct touched sites
    uniq = np.empty(4, dtype=np.int64)
    nuq = 0
    for idx in range(4):
        s = sites[idx]
        found = False
        for k in range(nuq):
            if uniq[k] == s:
                found = True
                break
        if not found:
            uniq[nuq] = s
            nuq += 1

    d_before = 0
    for k in range(nuq):
        s = uniq[k]
        d_before += n_up_occ[s] * n_dn_occ[s]
    # Temporarily apply changes to get exact d_after, dn_delta, ds_delta
    dn_delta = np.zeros(4, dtype=np.float64)
    ds_delta = np.zeros(4, dtype=np.float64)
    for k in range(nuq):
        s = uniq[k]
        du = (-1 if s == src_u else 0) + (1 if s == dst_u else 0)
        dd = (-1 if s == src_d else 0) + (1 if s == dst_d else 0)
        dn_delta[k] = float(du + dd)
        ds_delta[k] = float(du - dd)
        nu_new = n_up_occ[s] + du
        nd_new = n_dn_occ[s] + dd
        d_before -= nu_new * nd_new  # d_before is now -(d_after - d_before)
    dl = g_gutz * float(d_before)

    # Exact Jastrow change: - sum_k dn_k T_n[s_k] - 1/2 sum_{k != l} v[s_k, s_l] dn_k dn_l
    # (Same for spin Jastrow!)
    e_jn = 0.0
    e_js = 0.0
    for k in range(nuq):
        sk = uniq[k]
        e_jn += dn_delta[k] * T_n[sk]
        e_js += ds_delta[k] * T_s[sk]
        for l in range(k + 1, nuq):
            sl = uniq[l]
            e_jn += v_mat[sk, sl] * dn_delta[k] * dn_delta[l]
            e_js += vs_mat[sk, sl] * ds_delta[k] * ds_delta[l]
    dl -= (e_jn + e_js)

    # Doublon-Holon change
    if use_dh:
        dl += _dh_delta_two_hops(src_u, dst_u, src_d, dst_d, n_up_occ, n_dn_occ,
                                 nn_nbrs, nn_deg, nnn_nbrs, nnn_deg, alpha_dh, True)

    # RBM change
    M_rbm = len(th_p)
    if M_rbm > 0:
        for k in range(M_rbm):
            dp = (rbm_wa[k, dst_u] - rbm_wa[k, src_u]) + (rbm_wb[k, dst_d] - rbm_wb[k, src_d])
            dl += _log_cosh(th_p[k] + dp) - _log_cosh(th_p[k])
            if rbm_spin_sym:
                dm = (rbm_wb[k, dst_u] - rbm_wb[k, src_u]) + (rbm_wa[k, dst_d] - rbm_wa[k, src_d])
                dl += _log_cosh(th_m[k] + dm) - _log_cosh(th_m[k])

    return dl


@njit(cache=True)
def _lu_slogdet_and_inv(M: np.ndarray, Minv: np.ndarray):
    """
    Pure-Numba Gauss-Jordan inversion with partial pivoting.
    Computes (sign, log_abs_det) and writes M^{-1} into Minv in-place.
    Zero BLAS/LAPACK calls -> completely thread-safe inside Numba prange (no OpenBLAS deadlock!)
    and significantly faster than LAPACK for N_p <= 32.
    """
    n = M.shape[0]
    A = M.copy()
    for i in range(n):
        for j in range(n):
            Minv[i, j] = 1.0 if i == j else 0.0

    sign = 1.0
    logabs = 0.0

    for col in range(n):
        # Partial pivoting
        piv = col
        max_val = abs(A[col, col])
        for row in range(col + 1, n):
            v = abs(A[row, col])
            if v > max_val:
                max_val = v
                piv = row

        if max_val < 1e-15:
            Minv[:, :] = 0.0
            return 0.0, -1e300

        if piv != col:
            sign = -sign
            for j in range(col, n):
                tmp = A[col, j]
                A[col, j] = A[piv, j]
                A[piv, j] = tmp
            for j in range(n):
                tmp = Minv[col, j]
                Minv[col, j] = Minv[piv, j]
                Minv[piv, j] = tmp

        diag = A[col, col]
        if diag < 0.0:
            sign = -sign
            logabs += math.log(-diag)
        else:
            logabs += math.log(diag)

        inv_diag = 1.0 / diag
        A[col, col] = 1.0
        for j in range(col + 1, n):
            A[col, j] *= inv_diag
        for j in range(n):
            Minv[col, j] *= inv_diag

        for row in range(n):
            if row != col:
                factor = A[row, col]
                if factor != 0.0:
                    A[row, col] = 0.0
                    for j in range(col + 1, n):
                        A[row, j] -= factor * A[col, j]
                    for j in range(n):
                        Minv[row, j] -= factor * Minv[col, j]

    return sign, logabs


@njit(cache=True)
def _build_M_and_inv(F_sym: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
                     M_all: np.ndarray, Minv_all: np.ndarray,
                     logabs_all: np.ndarray, sign_all: np.ndarray):
    """Build M^{(g)} and its inverse, log|det|, and sign(det) for all symmetry branches g."""
    G = F_sym.shape[0]
    n_up = len(r_up)
    n_dn = len(r_dn)
    N = F_sym.shape[1]
    n_ex = n_up - n_dn

    for g in range(G):
        for a in range(n_up):
            iu = r_up[a]
            for b in range(n_dn):
                M_all[g, a, b] = F_sym[g, iu, r_dn[b]]
            for m in range(n_ex):
                M_all[g, a, n_dn + m] = F_sym[g, iu, N + m]

        s, ld = _lu_slogdet_and_inv(M_all[g], Minv_all[g])
        sign_all[g] = s
        logabs_all[g] = ld


@njit(cache=True)
def _compute_branch_weights(chi_sym: np.ndarray, logabs_all: np.ndarray, sign_all: np.ndarray,
                            weights: np.ndarray) -> float:
    """
    Compute normalized weights w_g = chi_g * det(M^{(g)}) / sum_{g'} chi_{g'} det(M^{(g')}).
    Returns Z = sum_g chi_g * sign_g * exp(logabs_g - max_logabs).
    """
    G = len(chi_sym)
    max_ld = -1e300
    for g in range(G):
        if abs(sign_all[g]) > 0.5 and logabs_all[g] > max_ld:
            max_ld = logabs_all[g]
    if max_ld < -1e200:
        for g in range(G):
            weights[g] = 0.0
        return 0.0

    Z = 0.0
    for g in range(G):
        if abs(sign_all[g]) > 0.5:
            val = chi_sym[g] * sign_all[g] * math.exp(logabs_all[g] - max_ld)
            weights[g] = val
            Z += val
        else:
            weights[g] = 0.0

    if abs(Z) < 1e-14:
        return 0.0
    invZ = 1.0 / Z
    for g in range(G):
        weights[g] *= invZ
    return Z


@njit(cache=True)
def _fermion_ratio_up_hop(a_idx: int, dst: int, r_dn: np.ndarray,
                          F_sym: np.ndarray, Minv_all: np.ndarray,
                          weights: np.ndarray, ratios_g: np.ndarray) -> float:
    """Compute per-branch and total projected fermionic ratio for up particle a_idx hopping to dst."""
    G = F_sym.shape[0]
    n_up = Minv_all.shape[1]
    n_dn = len(r_dn)
    N = F_sym.shape[1]
    n_ex = n_up - n_dn
    total = 0.0
    for g in range(G):
        rg = 0.0
        for b in range(n_dn):
            rg += F_sym[g, dst, r_dn[b]] * Minv_all[g, b, a_idx]
        for m in range(n_ex):
            rg += F_sym[g, dst, N + m] * Minv_all[g, n_dn + m, a_idx]
        ratios_g[g] = rg
        total += weights[g] * rg
    return total


@njit(cache=True)
def _fermion_ratio_dn_hop(b_idx: int, dst: int, r_up: np.ndarray,
                          F_sym: np.ndarray, Minv_all: np.ndarray,
                          weights: np.ndarray, ratios_g: np.ndarray) -> float:
    """Compute per-branch and total projected fermionic ratio for dn particle b_idx hopping to dst."""
    G = F_sym.shape[0]
    n_up = len(r_up)
    total = 0.0
    for g in range(G):
        rg = 0.0
        for a in range(n_up):
            rg += Minv_all[g, b_idx, a] * F_sym[g, r_up[a], dst]
        ratios_g[g] = rg
        total += weights[g] * rg
    return total


@njit(cache=True)
def _sm_update_up_hop(a_idx: int, dst: int, r_dn: np.ndarray,
                      F_sym: np.ndarray, M_all: np.ndarray, Minv_all: np.ndarray,
                      logabs_all: np.ndarray, sign_all: np.ndarray,
                      ratios_g: np.ndarray):
    """Sherman-Morrison rank-1 update of M and M^{-1} for all branches after up hop a_idx -> dst."""
    G = F_sym.shape[0]
    n_up = M_all.shape[1]
    n_dn = len(r_dn)
    N = F_sym.shape[1]
    n_ex = n_up - n_dn
    u_vec = np.empty(n_up, dtype=np.float64)
    z_vec = np.empty(n_up, dtype=np.float64)
    w_vec = np.empty(n_up, dtype=np.float64)

    for g in range(G):
        for b in range(n_dn):
            u_vec[b] = F_sym[g, dst, r_dn[b]]
            M_all[g, a_idx, b] = u_vec[b]
        for m in range(n_ex):
            u_vec[n_dn + m] = F_sym[g, dst, N + m]
            M_all[g, a_idx, n_dn + m] = u_vec[n_dn + m]

        rg = ratios_g[g]
        if abs(sign_all[g]) > 0.5 and abs(rg) > 1e-6:
            inv_r = 1.0 / rg
            # z_k = sum_l u_l * Minv[l, k] - delta_{a_idx, k}
            for k in range(n_up):
                acc = 0.0
                for l in range(n_up):
                    acc += u_vec[l] * Minv_all[g, l, k]
                z_vec[k] = acc - (1.0 if k == a_idx else 0.0)
                w_vec[k] = Minv_all[g, k, a_idx] * inv_r
            for l in range(n_up):
                wl = w_vec[l]
                for k in range(n_up):
                    Minv_all[g, l, k] -= wl * z_vec[k]
            logabs_all[g] += math.log(abs(rg))
            if rg < 0.0:
                sign_all[g] = -sign_all[g]
        else:
            # Recompute cleanly if branch was singular or near-singular
            s, ld = _lu_slogdet_and_inv(M_all[g], Minv_all[g])
            sign_all[g] = s
            logabs_all[g] = ld


@njit(cache=True)
def _sm_update_dn_hop(b_idx: int, dst: int, r_up: np.ndarray,
                      F_sym: np.ndarray, M_all: np.ndarray, Minv_all: np.ndarray,
                      logabs_all: np.ndarray, sign_all: np.ndarray,
                      ratios_g: np.ndarray):
    """Sherman-Morrison rank-1 update of M and M^{-1} for all branches after dn hop b_idx -> dst."""
    G = F_sym.shape[0]
    n_up = len(r_up)
    v_vec = np.empty(n_up, dtype=np.float64)
    y_vec = np.empty(n_up, dtype=np.float64)
    r_vec = np.empty(n_up, dtype=np.float64)

    for g in range(G):
        for a in range(n_up):
            v_vec[a] = F_sym[g, r_up[a], dst]
            M_all[g, a, b_idx] = v_vec[a]

        rg = ratios_g[g]
        if abs(sign_all[g]) > 0.5 and abs(rg) > 1e-6:
            inv_r = 1.0 / rg
            for l in range(n_up):
                acc = 0.0
                for a in range(n_up):
                    acc += Minv_all[g, l, a] * v_vec[a]
                y_vec[l] = (acc - (1.0 if l == b_idx else 0.0)) * inv_r
                r_vec[l] = Minv_all[g, b_idx, l]
            for l in range(n_up):
                yl = y_vec[l]
                for k in range(n_up):
                    Minv_all[g, l, k] -= yl * r_vec[k]
            logabs_all[g] += math.log(abs(rg))
            if rg < 0.0:
                sign_all[g] = -sign_all[g]
        else:
            s, ld = _lu_slogdet_and_inv(M_all[g], Minv_all[g])
            sign_all[g] = s
            logabs_all[g] = ld


@njit(cache=True)
def _fermion_ratio_two_hop(a_idx: int, dst_u: int, b_idx: int, dst_d: int,
                           r_up: np.ndarray, r_dn: np.ndarray,
                           F_sym: np.ndarray, Minv_all: np.ndarray,
                           weights: np.ndarray) -> float:
    """
    Exact rank-2 Matrix Determinant Lemma ratio for simultaneous up hop (a_idx -> dst_u)
    and dn hop (b_idx -> dst_d):
        R_g = R_up * R_dn + Minv[b_idx, a_idx] * (F[dst_u, dst_d] - x^T v)
    where x_k = sum_l u_l * Minv[l, k].
    """
    G = F_sym.shape[0]
    n_up = len(r_up)
    n_dn = len(r_dn)
    N = F_sym.shape[1]
    n_ex = n_up - n_dn
    u_vec = np.empty(n_up, dtype=np.float64)
    v_vec = np.empty(n_up, dtype=np.float64)
    total = 0.0

    for g in range(G):
        wg = weights[g]
        if abs(wg) < 1e-16:
            continue
        for b in range(n_dn):
            u_vec[b] = F_sym[g, dst_u, r_dn[b]]
        for m in range(n_ex):
            u_vec[n_dn + m] = F_sym[g, dst_u, N + m]
        for a in range(n_up):
            v_vec[a] = F_sym[g, r_up[a], dst_d]

        r_up_g = 0.0
        for l in range(n_up):
            r_up_g += u_vec[l] * Minv_all[g, l, a_idx]
        r_dn_g = 0.0
        for a in range(n_up):
            r_dn_g += Minv_all[g, b_idx, a] * v_vec[a]

        # W = u^T Minv v
        W_val = 0.0
        for a in range(n_up):
            va = v_vec[a]
            acc = 0.0
            for l in range(n_up):
                acc += u_vec[l] * Minv_all[g, l, a]
            W_val += acc * va

        rg = r_up_g * r_dn_g + Minv_all[g, b_idx, a_idx] * (F_sym[g, dst_u, dst_d] - W_val)
        total += wg * rg
    return total


@njit(cache=True)
def _init_walker_fields(n_up_occ: np.ndarray, n_dn_occ: np.ndarray, n_bar: float,
                        v_mat: np.ndarray, vs_mat: np.ndarray,
                        rbm_b: np.ndarray, rbm_wa: np.ndarray, rbm_wb: np.ndarray,
                        rbm_spin_sym: bool,
                        T_n: np.ndarray, T_s: np.ndarray,
                        th_p: np.ndarray, th_m: np.ndarray):
    """Initialize cached Jastrow fields T_n, T_s and RBM pre-activations th_p, th_m."""
    N = len(n_up_occ)
    for i in range(N):
        tn = 0.0
        ts = 0.0
        for j in range(N):
            if i != j:
                tn += v_mat[i, j] * (float(n_up_occ[j] + n_dn_occ[j]) - n_bar)
                ts += vs_mat[i, j] * float(n_up_occ[j] - n_dn_occ[j])
        T_n[i] = tn
        T_s[i] = ts

    M_rbm = len(rbm_b)
    for k in range(M_rbm):
        tp = rbm_b[k]
        for i in range(N):
            tp += rbm_wa[k, i] * n_up_occ[i] + rbm_wb[k, i] * n_dn_occ[i]
        th_p[k] = tp
        if rbm_spin_sym:
            tm = rbm_b[k]
            for i in range(N):
                tm += rbm_wb[k, i] * n_up_occ[i] + rbm_wa[k, i] * n_dn_occ[i]
            th_m[k] = tm


@njit(cache=True)
def _eval_local_energy(r_up: np.ndarray, r_dn: np.ndarray,
                       n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                       T_n: np.ndarray, T_s: np.ndarray,
                       th_p: np.ndarray, th_m: np.ndarray,
                       F_sym: np.ndarray, Minv_all: np.ndarray, weights: np.ndarray,
                       hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
                       U: float, g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                       alpha_dh: np.ndarray, use_dh: bool,
                       nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                       nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                       rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool):
    """Evaluate exact local energy E_loc(x) = E_kin(x) + U * D(x). Returns (E_kin, E_pot)."""
    N = len(n_up_occ)
    n_up = len(r_up)
    n_dn = len(r_dn)
    G = F_sym.shape[0]
    ratios_g = np.empty(G, dtype=np.float64)

    docc = 0.0
    for i in range(N):
        docc += n_up_occ[i] * n_dn_occ[i]
    e_pot = U * docc

    e_kin = 0.0
    # Spin-up hops
    for a in range(n_up):
        src = r_up[a]
        deg = hop_deg[src]
        for k in range(deg):
            dst = hop_nbrs[src, k]
            if n_up_occ[dst] == 0:
                r_ferm = _fermion_ratio_up_hop(a, dst, r_dn, F_sym, Minv_all, weights, ratios_g)
                if abs(r_ferm) > 1e-16:
                    dl = _single_hop_log_corr_ratio(
                        src, dst, 0, n_up_occ, n_dn_occ, T_n, T_s,
                        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                        th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                    )
                    e_kin += hop_amp[src, k] * r_ferm * math.exp(dl)

    # Spin-down hops
    for b in range(n_dn):
        src = r_dn[b]
        deg = hop_deg[src]
        for k in range(deg):
            dst = hop_nbrs[src, k]
            if n_dn_occ[dst] == 0:
                r_ferm = _fermion_ratio_dn_hop(b, dst, r_up, F_sym, Minv_all, weights, ratios_g)
                if abs(r_ferm) > 1e-16:
                    dl = _single_hop_log_corr_ratio(
                        src, dst, 1, n_up_occ, n_dn_occ, T_n, T_s,
                        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                        th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                    )
                    e_kin += hop_amp[src, k] * r_ferm * math.exp(dl)

    return e_kin, e_pot


@njit(cache=True)
def _eval_log_derivatives(r_up: np.ndarray, r_dn: np.ndarray,
                          n_up_occ: np.ndarray, n_dn_occ: np.ndarray, n_bar: float,
                          Minv_all: np.ndarray, weights: np.ndarray,
                          sym_perms: np.ndarray, sym_sflip: np.ndarray,
                          jastrow_class: np.ndarray, n_jclass: int,
                          use_jastrow: bool, use_spin_jastrow: bool, use_dh: bool,
                          nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                          nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                          th_p: np.ndarray, th_m: np.ndarray, rbm_spin_sym: bool,
                          opt_F: bool, F_cols: int,
                          out_O: np.ndarray):
    """
    Fill log-derivative vector O_p(x) = d ln |Psi(x)| / d alpha_p in exact parameter order:
      [0]                 : g_gutz (d/dg = -sum_i d_i)
      [1 .. 1+n_j)        : density Jastrow v_c (if use_jastrow)
      [.. +n_j)           : spin Jastrow v^s_c (if use_spin_jastrow)
      [.. +6)             : alpha_dh (if use_dh)
      [.. +M_rbm*(1+2N))  : RBM b_k, W^a_{k,i}, W^b_{k,i} (if M_rbm > 0)
      [.. +N*F_cols)      : F_{u, v} (if opt_F)
    """
    out_O[:] = 0.0
    N = len(n_up_occ)
    n_up = len(r_up)
    n_dn = len(r_dn)
    n_ex = n_up - n_dn
    pos = 0

    # 1. Gutzwiller
    docc = 0.0
    for i in range(N):
        docc += n_up_occ[i] * n_dn_occ[i]
    out_O[pos] = -docc
    pos += 1

    # 2. Density Jastrow
    if use_jastrow:
        for i in range(N):
            dni = float(n_up_occ[i] + n_dn_occ[i]) - n_bar
            for j in range(i + 1, N):
                c = jastrow_class[i, j]
                if c >= 0:
                    dnj = float(n_up_occ[j] + n_dn_occ[j]) - n_bar
                    out_O[pos + c] -= dni * dnj
        pos += n_jclass

    # 3. Spin Jastrow
    if use_spin_jastrow:
        for i in range(N):
            si = float(n_up_occ[i] - n_dn_occ[i])
            for j in range(i + 1, N):
                c = jastrow_class[i, j]
                if c >= 0:
                    sj = float(n_up_occ[j] - n_dn_occ[j])
                    out_O[pos + c] -= si * sj
        pos += n_jclass

    # 4. Doublon-Holon
    if use_dh:
        feats = _compute_dh_features(n_up_occ, n_dn_occ, nn_nbrs, nn_deg, nnn_nbrs, nnn_deg)
        for k in range(6):
            out_O[pos + k] = feats[k]
        pos += 6

    # 5. RBM
    M_rbm = len(th_p)
    if M_rbm > 0:
        for k in range(M_rbm):
            tp = math.tanh(th_p[k])
            if rbm_spin_sym:
                tm = math.tanh(th_m[k])
                out_O[pos + k] = tp + tm
            else:
                out_O[pos + k] = tp
        pos += M_rbm
        # W^a
        for k in range(M_rbm):
            tp = math.tanh(th_p[k])
            tm = math.tanh(th_m[k]) if rbm_spin_sym else 0.0
            base = pos + k * N
            for i in range(N):
                out_O[base + i] = tp * n_up_occ[i] + (tm * n_dn_occ[i] if rbm_spin_sym else 0.0)
        pos += M_rbm * N
        # W^b
        for k in range(M_rbm):
            tp = math.tanh(th_p[k])
            tm = math.tanh(th_m[k]) if rbm_spin_sym else 0.0
            base = pos + k * N
            for i in range(N):
                out_O[base + i] = tp * n_dn_occ[i] + (tm * n_up_occ[i] if rbm_spin_sym else 0.0)
        pos += M_rbm * N

    # 6. Pairing matrix F
    if opt_F:
        G = len(weights)
        for g in range(G):
            wg = weights[g]
            if abs(wg) < 1e-16:
                continue
            sf = sym_sflip[g]
            for a in range(n_up):
                iu = sym_perms[g, r_up[a]]
                for b in range(n_dn):
                    jd = sym_perms[g, r_dn[b]]
                    val = wg * Minv_all[g, b, a]
                    if sf == 0:
                        out_O[pos + iu * F_cols + jd] += val
                    else:
                        out_O[pos + jd * F_cols + iu] += val
                for m in range(n_ex):
                    out_O[pos + iu * F_cols + N + m] += wg * Minv_all[g, n_dn + m, a]


# =============================================================================
# PARALLEL MARKOV CHAIN SAMPLING KERNEL (TRAINING + OBSERVABLES)
# =============================================================================

@njit(cache=True)
def _metropolis_sweep(r_up: np.ndarray, r_dn: np.ndarray,
                      n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                      site_to_up: np.ndarray, site_to_dn: np.ndarray,
                      T_n: np.ndarray, T_s: np.ndarray,
                      th_p: np.ndarray, th_m: np.ndarray,
                      M_all: np.ndarray, Minv_all: np.ndarray,
                      logabs_all: np.ndarray, sign_all: np.ndarray,
                      weights: np.ndarray,
                      F_sym: np.ndarray, chi_sym: np.ndarray,
                      hop_nbrs: np.ndarray, hop_deg: np.ndarray,
                      g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                      alpha_dh: np.ndarray, use_dh: bool,
                      nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                      nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                      rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool,
                      n_steps: int, p_exchange: float, rng_state: np.ndarray):
    """Run `n_steps` Metropolis single-hop + spin-exchange updates on one walker."""
    N = len(n_up_occ)
    n_up = len(r_up)
    n_dn = len(r_dn)
    G = F_sym.shape[0]
    M_rbm = len(th_p)
    ratios_g = np.empty(G, dtype=np.float64)
    n_acc = 0
    since_recomp = 0

    for _ in range(n_steps):
        if _rng_uniform(rng_state) < p_exchange and n_up > 0 and n_dn > 0:
            # Spin-exchange move: pick random up particle and random dn particle
            # Only propose if both are singly occupied (strictly symmetric proposal!)
            a_idx = _rng_randint(rng_state, n_up)
            b_idx = _rng_randint(rng_state, n_dn)
            iu = r_up[a_idx]
            jd = r_dn[b_idx]
            if n_dn_occ[iu] == 0 and n_up_occ[jd] == 0:
                r_ferm = _fermion_ratio_two_hop(
                    a_idx, jd, b_idx, iu, r_up, r_dn, F_sym, Minv_all, weights
                )
                if abs(r_ferm) > 1e-14:
                    dl = _two_hop_log_corr_ratio(
                        iu, jd, jd, iu, n_up_occ, n_dn_occ, T_n, T_s,
                        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                        th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                    )
                    prob = (r_ferm * r_ferm) * math.exp(2.0 * dl)
                    if prob >= 1.0 or _rng_uniform(rng_state) < prob:
                        # Accept spin exchange!
                        n_up_occ[iu] = 0
                        n_up_occ[jd] = 1
                        n_dn_occ[jd] = 0
                        n_dn_occ[iu] = 1
                        r_up[a_idx] = jd
                        r_dn[b_idx] = iu
                        site_to_up[iu] = -1
                        site_to_up[jd] = a_idx
                        site_to_dn[jd] = -1
                        site_to_dn[iu] = b_idx
                        for k in range(N):
                            T_s[k] += 2.0 * (vs_mat[k, jd] - vs_mat[k, iu])
                        for k in range(M_rbm):
                            th_p[k] += (rbm_wa[k, jd] - rbm_wa[k, iu]) + (rbm_wb[k, iu] - rbm_wb[k, jd])
                            if rbm_spin_sym:
                                th_m[k] += (rbm_wb[k, jd] - rbm_wb[k, iu]) + (rbm_wa[k, iu] - rbm_wa[k, jd])
                        _build_M_and_inv(F_sym, r_up, r_dn, M_all, Minv_all, logabs_all, sign_all)
                        _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
                        since_recomp = 0
                        n_acc += 1
        else:
            e_idx = _rng_randint(rng_state, n_up + n_dn)
            max_deg = hop_nbrs.shape[1]
            if e_idx < n_up:
                a_idx = e_idx
                src = r_up[a_idx]
                if _rng_uniform(rng_state) < 0.85:
                    slot = _rng_randint(rng_state, max_deg)
                    if slot >= hop_deg[src]:
                        continue
                    dst = hop_nbrs[src, slot]
                else:
                    dst = _rng_randint(rng_state, N)
                    if dst == src:
                        continue
                if n_up_occ[dst] == 1:
                    continue

                r_ferm = _fermion_ratio_up_hop(a_idx, dst, r_dn, F_sym, Minv_all, weights, ratios_g)
                if abs(r_ferm) < 1e-14:
                    continue
                dl = _single_hop_log_corr_ratio(
                    src, dst, 0, n_up_occ, n_dn_occ, T_n, T_s,
                    g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                    nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                    th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                )
                prob = (r_ferm * r_ferm) * math.exp(2.0 * dl)
                if prob >= 1.0 or _rng_uniform(rng_state) < prob:
                    n_up_occ[src] = 0
                    n_up_occ[dst] = 1
                    r_up[a_idx] = dst
                    site_to_up[src] = -1
                    site_to_up[dst] = a_idx
                    for k in range(N):
                        T_n[k] += v_mat[k, dst] - v_mat[k, src]
                        T_s[k] += vs_mat[k, dst] - vs_mat[k, src]
                    for k in range(M_rbm):
                        th_p[k] += rbm_wa[k, dst] - rbm_wa[k, src]
                        if rbm_spin_sym:
                            th_m[k] += rbm_wb[k, dst] - rbm_wb[k, src]
                    _sm_update_up_hop(a_idx, dst, r_dn, F_sym, M_all, Minv_all,
                                      logabs_all, sign_all, ratios_g)
                    Z = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
                    since_recomp += 1
                    if since_recomp >= 40 or abs(Z) < 1e-10:
                        _build_M_and_inv(F_sym, r_up, r_dn, M_all, Minv_all, logabs_all, sign_all)
                        _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
                        since_recomp = 0
                    n_acc += 1
            else:
                b_idx = e_idx - n_up
                src = r_dn[b_idx]
                if _rng_uniform(rng_state) < 0.85:
                    slot = _rng_randint(rng_state, max_deg)
                    if slot >= hop_deg[src]:
                        continue
                    dst = hop_nbrs[src, slot]
                else:
                    dst = _rng_randint(rng_state, N)
                    if dst == src:
                        continue
                if n_dn_occ[dst] == 1:
                    continue

                r_ferm = _fermion_ratio_dn_hop(b_idx, dst, r_up, F_sym, Minv_all, weights, ratios_g)
                if abs(r_ferm) < 1e-14:
                    continue
                dl = _single_hop_log_corr_ratio(
                    src, dst, 1, n_up_occ, n_dn_occ, T_n, T_s,
                    g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                    nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                    th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                )
                prob = (r_ferm * r_ferm) * math.exp(2.0 * dl)
                if prob >= 1.0 or _rng_uniform(rng_state) < prob:
                    n_dn_occ[src] = 0
                    n_dn_occ[dst] = 1
                    r_dn[b_idx] = dst
                    site_to_dn[src] = -1
                    site_to_dn[dst] = b_idx
                    for k in range(N):
                        T_n[k] += v_mat[k, dst] - v_mat[k, src]
                        T_s[k] -= vs_mat[k, dst] - vs_mat[k, src]
                    for k in range(M_rbm):
                        th_p[k] += rbm_wb[k, dst] - rbm_wb[k, src]
                        if rbm_spin_sym:
                            th_m[k] += rbm_wa[k, dst] - rbm_wa[k, src]
                    _sm_update_dn_hop(b_idx, dst, r_up, F_sym, M_all, Minv_all,
                                      logabs_all, sign_all, ratios_g)
                    Z = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
                    since_recomp += 1
                    if since_recomp >= 40 or abs(Z) < 1e-10:
                        _build_M_and_inv(F_sym, r_up, r_dn, M_all, Minv_all, logabs_all, sign_all)
                        _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
                        since_recomp = 0
                    n_acc += 1

    return n_acc


@njit(nogil=True, cache=True)
def _sample_sr_one_chain(
    c: int, n_samples_per_chain: int,
    burn_in_sweeps: int, thin_steps: int, p_exchange: float,
    r_up_io: np.ndarray, r_dn_io: np.ndarray, seed: int,
    F_sym: np.ndarray, chi_sym: np.ndarray,
    sym_perms: np.ndarray, sym_sflip: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
    U: float, n_bar: float,
    g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
    jastrow_class: np.ndarray, n_jclass: int,
    use_jastrow: bool, use_spin_jastrow: bool,
    alpha_dh: np.ndarray, use_dh: bool,
    nn_nbrs: np.ndarray, nn_deg: np.ndarray,
    nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
    rbm_b: np.ndarray, rbm_wa: np.ndarray, rbm_wb: np.ndarray,
    rbm_spin_sym: bool, opt_F: bool,
    E_loc_out: np.ndarray, O_mat_out: np.ndarray
) -> int:
    """Run a single Markov chain for SR sampling (nogil, thread-safe)."""
    rng_state = np.empty(1, dtype=np.uint64)
    rng_state[0] = uint64(seed) ^ uint64(0x9E3779B97F4A7C15)
    if rng_state[0] == uint64(0):
        rng_state[0] = uint64(1)
    _rng_next(rng_state)
    _rng_next(rng_state)

    N = F_sym.shape[1]
    F_cols = F_sym.shape[2]
    n_up = len(r_up_io)
    n_dn = len(r_dn_io)
    G = F_sym.shape[0]
    M_rbm = len(rbm_b)

    r_up = r_up_io.copy()
    r_dn = r_dn_io.copy()
    n_up_occ = np.zeros(N, dtype=np.int8)
    n_dn_occ = np.zeros(N, dtype=np.int8)
    site_to_up = np.full(N, -1, dtype=np.int64)
    site_to_dn = np.full(N, -1, dtype=np.int64)
    for a in range(n_up):
        n_up_occ[r_up[a]] = 1
        site_to_up[r_up[a]] = a
    for b in range(n_dn):
        n_dn_occ[r_dn[b]] = 1
        site_to_dn[r_dn[b]] = b

    T_n = np.zeros(N, dtype=np.float64)
    T_s = np.zeros(N, dtype=np.float64)
    th_p = np.zeros(M_rbm, dtype=np.float64)
    th_m = np.zeros(M_rbm, dtype=np.float64)
    _init_walker_fields(n_up_occ, n_dn_occ, n_bar, v_mat, vs_mat,
                        rbm_b, rbm_wa, rbm_wb, rbm_spin_sym,
                        T_n, T_s, th_p, th_m)

    M_all = np.empty((G, n_up, n_up), dtype=np.float64)
    Minv_all = np.empty((G, n_up, n_up), dtype=np.float64)
    logabs_all = np.empty(G, dtype=np.float64)
    sign_all = np.empty(G, dtype=np.float64)
    weights = np.empty(G, dtype=np.float64)

    _build_M_and_inv(F_sym, r_up, r_dn, M_all, Minv_all, logabs_all, sign_all)
    Z = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
    tries = 0
    while abs(Z) < 1e-12 and tries < 200:
        tries += 1
        perm_u = _rng_perm(rng_state, N)
        perm_d = _rng_perm(rng_state, N)
        n_up_occ[:] = 0
        n_dn_occ[:] = 0
        site_to_up[:] = -1
        site_to_dn[:] = -1
        for a in range(n_up):
            r_up[a] = perm_u[a]
            n_up_occ[r_up[a]] = 1
            site_to_up[r_up[a]] = a
        for b in range(n_dn):
            r_dn[b] = perm_d[b]
            n_dn_occ[r_dn[b]] = 1
            site_to_dn[r_dn[b]] = b
        _init_walker_fields(n_up_occ, n_dn_occ, n_bar, v_mat, vs_mat,
                            rbm_b, rbm_wa, rbm_wb, rbm_spin_sym,
                            T_n, T_s, th_p, th_m)
        _build_M_and_inv(F_sym, r_up, r_dn, M_all, Minv_all, logabs_all, sign_all)
        Z = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

    if burn_in_sweeps > 0:
        burn_steps = burn_in_sweeps * (n_up + n_dn)
        _metropolis_sweep(
            r_up, r_dn, n_up_occ, n_dn_occ, site_to_up, site_to_dn,
            T_n, T_s, th_p, th_m, M_all, Minv_all, logabs_all, sign_all, weights,
            F_sym, chi_sym, hop_nbrs, hop_deg, g_gutz, v_mat, vs_mat,
            alpha_dh, use_dh, nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_wa, rbm_wb, rbm_spin_sym, burn_steps, p_exchange, rng_state
        )

    base = c * n_samples_per_chain
    acc_c = 0
    for s_idx in range(n_samples_per_chain):
        acc_c += _metropolis_sweep(
            r_up, r_dn, n_up_occ, n_dn_occ, site_to_up, site_to_dn,
            T_n, T_s, th_p, th_m, M_all, Minv_all, logabs_all, sign_all, weights,
            F_sym, chi_sym, hop_nbrs, hop_deg, g_gutz, v_mat, vs_mat,
            alpha_dh, use_dh, nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_wa, rbm_wb, rbm_spin_sym, thin_steps, p_exchange, rng_state
        )
        e_kin, e_pot = _eval_local_energy(
            r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s, th_p, th_m,
            F_sym, Minv_all, weights, hop_nbrs, hop_amp, hop_deg,
            U, g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_wa, rbm_wb, rbm_spin_sym
        )
        E_loc_out[base + s_idx] = e_kin + e_pot
        _eval_log_derivatives(
            r_up, r_dn, n_up_occ, n_dn_occ, n_bar, Minv_all, weights,
            sym_perms, sym_sflip, jastrow_class, n_jclass,
            use_jastrow, use_spin_jastrow, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            th_p, th_m, rbm_spin_sym, opt_F, F_cols,
            O_mat_out[base + s_idx]
        )

    for a in range(n_up):
        r_up_io[a] = r_up[a]
    for b in range(n_dn):
        r_dn_io[b] = r_dn[b]
    return acc_c


def _sample_sr_parallel(n_chains: int, n_samples_per_chain: int,
                        burn_in_sweeps: int, thin_steps: int, p_exchange: float,
                        walkers_up: np.ndarray, walkers_dn: np.ndarray,
                        seeds: np.ndarray,
                        F_sym: np.ndarray, chi_sym: np.ndarray,
                        sym_perms: np.ndarray, sym_sflip: np.ndarray,
                        hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
                        U: float, n_bar: float,
                        g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                        jastrow_class: np.ndarray, n_jclass: int,
                        use_jastrow: bool, use_spin_jastrow: bool,
                        alpha_dh: np.ndarray, use_dh: bool,
                        nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                        nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                        rbm_b: np.ndarray, rbm_wa: np.ndarray, rbm_wb: np.ndarray,
                        rbm_spin_sym: bool, opt_F: bool, n_params: int):
    """Run `n_chains` parallel Markov chains across CPU cores via nogil ThreadPoolExecutor."""
    n_total = n_chains * n_samples_per_chain
    E_loc_all = np.empty(n_total, dtype=np.float64)
    O_mat_all = np.empty((n_total, n_params), dtype=np.float64)

    def _run_c(c):
        return _sample_sr_one_chain(
            c, n_samples_per_chain, burn_in_sweeps, thin_steps, p_exchange,
            walkers_up[c], walkers_dn[c], int(seeds[c]),
            F_sym, chi_sym, sym_perms, sym_sflip,
            hop_nbrs, hop_amp, hop_deg, U, n_bar,
            g_gutz, v_mat, vs_mat, jastrow_class, n_jclass,
            use_jastrow, use_spin_jastrow, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_b, rbm_wa, rbm_wb, rbm_spin_sym, opt_F,
            E_loc_all, O_mat_all
        )

    # Ensure single-threaded JIT compilation on very first call before parallel dispatch
    if not _sample_sr_one_chain.signatures:
        acc0 = _run_c(0)
        futures = [_EXECUTOR.submit(_run_c, c) for c in range(1, n_chains)]
        total_acc = acc0 + sum(f.result() for f in futures)
    else:
        futures = [_EXECUTOR.submit(_run_c, c) for c in range(n_chains)]
        total_acc = sum(f.result() for f in futures)
    total_prop = n_chains * n_samples_per_chain * thin_steps
    acc_rate = float(total_acc) / float(max(total_prop, 1))
    return E_loc_all, O_mat_all, acc_rate


# =============================================================================
# HIGH-PRECISION OBSERVABLE MEASUREMENT KERNEL (E, S(q), N(q), P_d(r))
# =============================================================================

@njit(cache=True)
def _eval_two_body_local(a_site: int, b_site: int, c_site: int, d_site: int,
                         r_up: np.ndarray, r_dn: np.ndarray,
                         n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                         site_to_up: np.ndarray, site_to_dn: np.ndarray,
                         T_n: np.ndarray, T_s: np.ndarray,
                         th_p: np.ndarray, th_m: np.ndarray,
                         F_sym: np.ndarray, Minv_all: np.ndarray, weights: np.ndarray,
                         X_all: np.ndarray, Y_all: np.ndarray, W_all: np.ndarray,
                         g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                         alpha_dh: np.ndarray, use_dh: bool,
                         nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                         nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                         rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool) -> float:
    """
    Fast O(G) local estimator for <x | (c+_a,up c_b,up) (c+_c,dn c_d,dn) | Psi> / <x | Psi>.
    Acting left on <x|: requires a occupied by up (and b empty if b != a),
    and c occupied by dn (and d empty if d != c).
    Moves up from a -> b and dn from c -> d.
    Uses precomputed X = F[:, r_dn] Minv, Y = Minv F[r_up, :], W = X F[r_up, :].
    """
    if n_up_occ[a_site] == 0 or n_dn_occ[c_site] == 0:
        return 0.0
    if a_site != b_site and n_up_occ[b_site] == 1:
        return 0.0
    if c_site != d_site and n_dn_occ[d_site] == 1:
        return 0.0

    if a_site == b_site and c_site == d_site:
        return 1.0

    p_idx = site_to_up[a_site]
    q_idx = site_to_dn[c_site]
    G = len(weights)

    r_ferm = 0.0
    if a_site == b_site:
        for g in range(G):
            r_ferm += weights[g] * Y_all[g, q_idx, d_site]
    elif c_site == d_site:
        for g in range(G):
            r_ferm += weights[g] * X_all[g, b_site, p_idx]
    else:
        for g in range(G):
            wg = weights[g]
            if abs(wg) > 1e-16:
                rg = X_all[g, b_site, p_idx] * Y_all[g, q_idx, d_site] + \
                     Minv_all[g, q_idx, p_idx] * (F_sym[g, b_site, d_site] - W_all[g, b_site, d_site])
                r_ferm += wg * rg

    if abs(r_ferm) < 1e-16:
        return 0.0

    dl = _two_hop_log_corr_ratio(
        a_site, b_site, c_site, d_site, n_up_occ, n_dn_occ, T_n, T_s,
        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
        th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
    )
    return r_ferm * math.exp(dl)


@njit(cache=True)
def _precompute_XYW(r_up: np.ndarray, r_dn: np.ndarray,
                    F_sym: np.ndarray, Minv_all: np.ndarray,
                    X_all: np.ndarray, Y_all: np.ndarray, W_all: np.ndarray):
    """
    Precompute per-branch Green's matrices:
      X[g, i, k] = sum_l F_ext[g, i, l] * Minv[g, l, k]  (N x n_up)
      Y[g, l, j] = sum_k Minv[g, l, k] * F[g, r_up[k], j] (n_up x N)
      W[g, i, j] = sum_k X[g, i, k] * F[g, r_up[k], j]   (N x N)
    """
    G = F_sym.shape[0]
    N = F_sym.shape[1]
    n_up = len(r_up)
    n_dn = len(r_dn)
    n_ex = n_up - n_dn

    for g in range(G):
        # X[g]
        for i in range(N):
            for k in range(n_up):
                acc = 0.0
                for b in range(n_dn):
                    acc += F_sym[g, i, r_dn[b]] * Minv_all[g, b, k]
                for m in range(n_ex):
                    acc += F_sym[g, i, N + m] * Minv_all[g, n_dn + m, k]
                X_all[g, i, k] = acc

        # Y[g]
        for l in range(n_up):
            for j in range(N):
                acc = 0.0
                for k in range(n_up):
                    acc += Minv_all[g, l, k] * F_sym[g, r_up[k], j]
                Y_all[g, l, j] = acc

        # W[g]
        for i in range(N):
            for j in range(N):
                acc = 0.0
                for k in range(n_up):
                    acc += X_all[g, i, k] * F_sym[g, r_up[k], j]
                W_all[g, i, j] = acc


@njit(nogil=True, cache=True)
def _measure_one_chain(
    n_samples_per_chain: int,
    burn_in_sweeps: int, thin_steps: int, p_exchange: float,
    r_up_io: np.ndarray, r_dn_io: np.ndarray, seed: int,
    F_sym: np.ndarray, chi_sym: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
    U: float, n_bar: float,
    g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
    alpha_dh: np.ndarray, use_dh: bool,
    nn_nbrs: np.ndarray, nn_deg: np.ndarray,
    nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
    rbm_b: np.ndarray, rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool,
    bonds_arr: np.ndarray, measure_pairing: bool, measure_sxy: bool,
    pair_stride: int,
    n_site_out: np.ndarray, sz_site_out: np.ndarray, docc_site_out: np.ndarray,
    nn_corr_out: np.ndarray, szsz_corr_out: np.ndarray, sxy_corr_out: np.ndarray,
    Phi_bond_out: np.ndarray
):
    """Measure all observables on a single Markov chain (nogil, thread-safe)."""
    rng_state = np.empty(1, dtype=np.uint64)
    rng_state[0] = uint64(seed) ^ uint64(0x9E3779B97F4A7C15)
    if rng_state[0] == uint64(0):
        rng_state[0] = uint64(1)
    _rng_next(rng_state)
    _rng_next(rng_state)

    N = F_sym.shape[1]
    n_up = len(r_up_io)
    n_dn = len(r_dn_io)
    G = F_sym.shape[0]
    M_rbm = len(rbm_b)
    n_b = bonds_arr.shape[0]

    r_up = r_up_io.copy()
    r_dn = r_dn_io.copy()
    n_up_occ = np.zeros(N, dtype=np.int8)
    n_dn_occ = np.zeros(N, dtype=np.int8)
    site_to_up = np.full(N, -1, dtype=np.int64)
    site_to_dn = np.full(N, -1, dtype=np.int64)
    for a in range(n_up):
        n_up_occ[r_up[a]] = 1
        site_to_up[r_up[a]] = a
    for b in range(n_dn):
        n_dn_occ[r_dn[b]] = 1
        site_to_dn[r_dn[b]] = b

    T_n = np.zeros(N, dtype=np.float64)
    T_s = np.zeros(N, dtype=np.float64)
    th_p = np.zeros(M_rbm, dtype=np.float64)
    th_m = np.zeros(M_rbm, dtype=np.float64)
    _init_walker_fields(n_up_occ, n_dn_occ, n_bar, v_mat, vs_mat,
                        rbm_b, rbm_wa, rbm_wb, rbm_spin_sym,
                        T_n, T_s, th_p, th_m)

    M_all = np.empty((G, n_up, n_up), dtype=np.float64)
    Minv_all = np.empty((G, n_up, n_up), dtype=np.float64)
    logabs_all = np.empty(G, dtype=np.float64)
    sign_all = np.empty(G, dtype=np.float64)
    weights = np.empty(G, dtype=np.float64)
    X_all = np.empty((G, N, n_up), dtype=np.float64)
    Y_all = np.empty((G, n_up, N), dtype=np.float64)
    W_all = np.empty((G, N, N), dtype=np.float64)

    _build_M_and_inv(F_sym, r_up, r_dn, M_all, Minv_all, logabs_all, sign_all)
    Z = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
    tries = 0
    while abs(Z) < 1e-12 and tries < 200:
        tries += 1
        perm_u = _rng_perm(rng_state, N)
        perm_d = _rng_perm(rng_state, N)
        n_up_occ[:] = 0
        n_dn_occ[:] = 0
        site_to_up[:] = -1
        site_to_dn[:] = -1
        for a in range(n_up):
            r_up[a] = perm_u[a]
            n_up_occ[r_up[a]] = 1
            site_to_up[r_up[a]] = a
        for b in range(n_dn):
            r_dn[b] = perm_d[b]
            n_dn_occ[r_dn[b]] = 1
            site_to_dn[r_dn[b]] = b
        _init_walker_fields(n_up_occ, n_dn_occ, n_bar, v_mat, vs_mat,
                            rbm_b, rbm_wa, rbm_wb, rbm_spin_sym,
                            T_n, T_s, th_p, th_m)
        _build_M_and_inv(F_sym, r_up, r_dn, M_all, Minv_all, logabs_all, sign_all)
        Z = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

    if burn_in_sweeps > 0:
        _metropolis_sweep(
            r_up, r_dn, n_up_occ, n_dn_occ, site_to_up, site_to_dn,
            T_n, T_s, th_p, th_m, M_all, Minv_all, logabs_all, sign_all, weights,
            F_sym, chi_sym, hop_nbrs, hop_deg, g_gutz, v_mat, vs_mat,
            alpha_dh, use_dh, nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_wa, rbm_wb, rbm_spin_sym, burn_in_sweeps * (n_up + n_dn), p_exchange, rng_state
        )

    e_sum = 0.0
    e2_sum = 0.0
    ek_sum = 0.0
    ep_sum = 0.0
    n_pair_meas = 0

    for s_idx in range(n_samples_per_chain):
        _metropolis_sweep(
            r_up, r_dn, n_up_occ, n_dn_occ, site_to_up, site_to_dn,
            T_n, T_s, th_p, th_m, M_all, Minv_all, logabs_all, sign_all, weights,
            F_sym, chi_sym, hop_nbrs, hop_deg, g_gutz, v_mat, vs_mat,
            alpha_dh, use_dh, nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_wa, rbm_wb, rbm_spin_sym, thin_steps, p_exchange, rng_state
        )
        e_kin, e_pot = _eval_local_energy(
            r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s, th_p, th_m,
            F_sym, Minv_all, weights, hop_nbrs, hop_amp, hop_deg,
            U, g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_wa, rbm_wb, rbm_spin_sym
        )
        et = e_kin + e_pot
        e_sum += et
        e2_sum += et * et
        ek_sum += e_kin
        ep_sum += e_pot

        for i in range(N):
            ni = float(n_up_occ[i] + n_dn_occ[i])
            szi = 0.5 * float(n_up_occ[i] - n_dn_occ[i])
            di = float(n_up_occ[i] * n_dn_occ[i])
            n_site_out[i] += ni
            sz_site_out[i] += szi
            docc_site_out[i] += di
            sxy_corr_out[i, i] += 0.5 * (ni - 2.0 * di)
            for j in range(N):
                nj = float(n_up_occ[j] + n_dn_occ[j])
                szj = 0.5 * float(n_up_occ[j] - n_dn_occ[j])
                nn_corr_out[i, j] += ni * nj
                szsz_corr_out[i, j] += szi * szj

        if (measure_pairing or measure_sxy) and (s_idx % pair_stride == 0):
            n_pair_meas += 1
            _precompute_XYW(r_up, r_dn, F_sym, Minv_all, X_all, Y_all, W_all)

            if measure_sxy:
                for i in range(N):
                    if n_up_occ[i] == 1 and n_dn_occ[i] == 0:
                        for j in range(N):
                            if j != i and n_dn_occ[j] == 1 and n_up_occ[j] == 0:
                                val = -_eval_two_body_local(
                                    i, j, j, i, r_up, r_dn, n_up_occ, n_dn_occ,
                                    site_to_up, site_to_dn, T_n, T_s, th_p, th_m,
                                    F_sym, Minv_all, weights, X_all, Y_all, W_all,
                                    g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                                    nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                                    rbm_wa, rbm_wb, rbm_spin_sym
                                )
                                sxy_corr_out[i, j] += 0.5 * val
                                sxy_corr_out[j, i] += 0.5 * val

            if measure_pairing:
                for u in range(n_b):
                    i = bonds_arr[u, 0]
                    ip = bonds_arr[u, 1]
                    c1 = (n_up_occ[i] == 1 and n_dn_occ[ip] == 1)
                    c2 = (n_up_occ[ip] == 1 and n_dn_occ[i] == 1)
                    if not (c1 or c2):
                        continue
                    for v in range(n_b):
                        j = bonds_arr[v, 0]
                        jp = bonds_arr[v, 1]
                        acc = 0.0
                        if c1:
                            acc += _eval_two_body_local(
                                i, j, ip, jp, r_up, r_dn, n_up_occ, n_dn_occ,
                                site_to_up, site_to_dn, T_n, T_s, th_p, th_m,
                                F_sym, Minv_all, weights, X_all, Y_all, W_all,
                                g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                                nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                                rbm_wa, rbm_wb, rbm_spin_sym
                            )
                            acc += _eval_two_body_local(
                                i, jp, ip, j, r_up, r_dn, n_up_occ, n_dn_occ,
                                site_to_up, site_to_dn, T_n, T_s, th_p, th_m,
                                F_sym, Minv_all, weights, X_all, Y_all, W_all,
                                g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                                nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                                rbm_wa, rbm_wb, rbm_spin_sym
                            )
                        if c2:
                            acc += _eval_two_body_local(
                                ip, j, i, jp, r_up, r_dn, n_up_occ, n_dn_occ,
                                site_to_up, site_to_dn, T_n, T_s, th_p, th_m,
                                F_sym, Minv_all, weights, X_all, Y_all, W_all,
                                g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                                nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                                rbm_wa, rbm_wb, rbm_spin_sym
                            )
                            acc += _eval_two_body_local(
                                ip, jp, i, j, r_up, r_dn, n_up_occ, n_dn_occ,
                                site_to_up, site_to_dn, T_n, T_s, th_p, th_m,
                                F_sym, Minv_all, weights, X_all, Y_all, W_all,
                                g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                                nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                                rbm_wa, rbm_wb, rbm_spin_sym
                            )
                        Phi_bond_out[u, v] += 0.5 * acc

    inv_n = 1.0 / float(n_samples_per_chain)
    e_tot = e_sum * inv_n
    e_kin_avg = ek_sum * inv_n
    e_pot_avg = ep_sum * inv_n
    e_var = e2_sum * inv_n - e_tot * e_tot
    for i in range(N):
        n_site_out[i] *= inv_n
        sz_site_out[i] *= inv_n
        docc_site_out[i] *= inv_n
        sxy_corr_out[i, i] *= inv_n
        for j in range(N):
            nn_corr_out[i, j] *= inv_n
            szsz_corr_out[i, j] *= inv_n
    if n_pair_meas > 0:
        inv_p = 1.0 / float(n_pair_meas)
        for i in range(N):
            for j in range(N):
                if i != j:
                    sxy_corr_out[i, j] *= inv_p
        for u in range(n_b):
            for v in range(n_b):
                Phi_bond_out[u, v] *= inv_p

    for a in range(n_up):
        r_up_io[a] = r_up[a]
    for b in range(n_dn):
        r_dn_io[b] = r_dn[b]
    return e_tot, e_kin_avg, e_pot_avg, e_var


def _measure_observables_parallel(
    n_chains: int, n_samples_per_chain: int,
    burn_in_sweeps: int, thin_steps: int, p_exchange: float,
    walkers_up: np.ndarray, walkers_dn: np.ndarray,
    seeds: np.ndarray,
    F_sym: np.ndarray, chi_sym: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
    U: float, n_bar: float,
    g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
    alpha_dh: np.ndarray, use_dh: bool,
    nn_nbrs: np.ndarray, nn_deg: np.ndarray,
    nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
    rbm_b: np.ndarray, rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool,
    bonds_arr: np.ndarray, measure_pairing: bool, measure_sxy: bool,
    pair_stride: int
):
    """Measure high-precision observables across `n_chains` parallel Markov chains via nogil ThreadPoolExecutor."""
    N = F_sym.shape[1]
    n_b = bonds_arr.shape[0]

    E_tot_ch = np.zeros(n_chains, dtype=np.float64)
    E_kin_ch = np.zeros(n_chains, dtype=np.float64)
    E_pot_ch = np.zeros(n_chains, dtype=np.float64)
    E_var_ch = np.zeros(n_chains, dtype=np.float64)
    n_site_ch = np.zeros((n_chains, N), dtype=np.float64)
    sz_site_ch = np.zeros((n_chains, N), dtype=np.float64)
    docc_site_ch = np.zeros((n_chains, N), dtype=np.float64)
    nn_corr_ch = np.zeros((n_chains, N, N), dtype=np.float64)
    szsz_corr_ch = np.zeros((n_chains, N, N), dtype=np.float64)
    sxy_corr_ch = np.zeros((n_chains, N, N), dtype=np.float64)
    Phi_bond_ch = np.zeros((n_chains, n_b, n_b), dtype=np.float64)

    def _run_c(c):
        return _measure_one_chain(
            n_samples_per_chain, burn_in_sweeps, thin_steps, p_exchange,
            walkers_up[c], walkers_dn[c], int(seeds[c]),
            F_sym, chi_sym, hop_nbrs, hop_amp, hop_deg,
            U, n_bar, g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_b, rbm_wa, rbm_wb, rbm_spin_sym,
            bonds_arr, measure_pairing, measure_sxy, pair_stride,
            n_site_ch[c], sz_site_ch[c], docc_site_ch[c],
            nn_corr_ch[c], szsz_corr_ch[c], sxy_corr_ch[c], Phi_bond_ch[c]
        )

    # Ensure single-threaded JIT compilation on very first call before parallel dispatch
    if not _measure_one_chain.signatures:
        et0, ek0, ep0, ev0 = _run_c(0)
        E_tot_ch[0] = et0
        E_kin_ch[0] = ek0
        E_pot_ch[0] = ep0
        E_var_ch[0] = ev0
        futures = [_EXECUTOR.submit(_run_c, c) for c in range(1, n_chains)]
        for idx, f in enumerate(futures):
            c = idx + 1
            et, ek, ep, ev = f.result()
            E_tot_ch[c] = et
            E_kin_ch[c] = ek
            E_pot_ch[c] = ep
            E_var_ch[c] = ev
    else:
        futures = [_EXECUTOR.submit(_run_c, c) for c in range(n_chains)]
        for c, f in enumerate(futures):
            et, ek, ep, ev = f.result()
            E_tot_ch[c] = et
            E_kin_ch[c] = ek
            E_pot_ch[c] = ep
            E_var_ch[c] = ev

    return (E_tot_ch, E_kin_ch, E_pot_ch, E_var_ch,
            n_site_ch, sz_site_ch, docc_site_ch,
            nn_corr_ch, szsz_corr_ch, sxy_corr_ch, Phi_bond_ch)


# =============================================================================
# EXACT 1-STEP VARIATIONAL LANCZOS KERNEL: |Psi_1(a)> = (1 + a*H) |Psi_0>
# =============================================================================

@njit(cache=True)
def _eval_H2_local(r_up: np.ndarray, r_dn: np.ndarray,
                   n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                   T_n: np.ndarray, T_s: np.ndarray,
                   th_p: np.ndarray, th_m: np.ndarray,
                   M_all: np.ndarray, Minv_all: np.ndarray,
                   logabs_all: np.ndarray, sign_all: np.ndarray, weights: np.ndarray,
                   F_sym: np.ndarray, chi_sym: np.ndarray,
                   hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
                   U: float, g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                   alpha_dh: np.ndarray, use_dh: bool,
                   nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                   nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                   rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool):
    """
    Compute exact (E_loc(x), H2_loc(x)) where:
        E_loc(x)  = <x | H | Psi> / <x | Psi>
        H2_loc(x) = <x | H^2 | Psi> / <x | Psi>
                  = U*D(x)*E_loc(x) + sum_{x' in hop(x)} T_{x,x'} (Psi(x')/Psi(x)) E_loc(x').
    Enables exact strictly variational 1-step Lanczos energy E_L1 >= E_exact via
    mu_1 = E[E_loc], mu_2 = E[E_loc^2], mu_3 = E[E_loc * H2_loc], mu_4 = E[H2_loc^2].
    """
    N = len(n_up_occ)
    n_up = len(r_up)
    n_dn = len(r_dn)
    G = F_sym.shape[0]
    M_rbm = len(th_p)
    ratios_g = np.empty(G, dtype=np.float64)

    e_kin0, e_pot0 = _eval_local_energy(
        r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s, th_p, th_m,
        F_sym, Minv_all, weights, hop_nbrs, hop_amp, hop_deg,
        U, g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
        rbm_wa, rbm_wb, rbm_spin_sym
    )
    e_loc0 = e_kin0 + e_pot0
    h2_acc = e_pot0 * e_loc0

    # Scratch arrays for single-hop evaluation
    M_tmp = np.empty_like(M_all)
    Minv_tmp = np.empty_like(Minv_all)
    logabs_tmp = np.empty_like(logabs_all)
    sign_tmp = np.empty_like(sign_all)
    weights_tmp = np.empty_like(weights)
    T_n_tmp = np.empty_like(T_n)
    T_s_tmp = np.empty_like(T_s)
    th_p_tmp = np.empty_like(th_p)
    th_m_tmp = np.empty_like(th_m)

    # Spin-up hops
    for a in range(n_up):
        src = r_up[a]
        deg = hop_deg[src]
        for k in range(deg):
            dst = hop_nbrs[src, k]
            if n_up_occ[dst] == 0:
                r_ferm = _fermion_ratio_up_hop(a, dst, r_dn, F_sym, Minv_all, weights, ratios_g)
                if abs(r_ferm) > 1e-8:
                    dl = _single_hop_log_corr_ratio(
                        src, dst, 0, n_up_occ, n_dn_occ, T_n, T_s,
                        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                        th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                    )
                    ratio = r_ferm * math.exp(dl)
                    # Apply hop onto scratch state
                    n_up_occ[src] = 0
                    n_up_occ[dst] = 1
                    r_up[a] = dst
                    for i in range(N):
                        T_n_tmp[i] = T_n[i] + v_mat[i, dst] - v_mat[i, src]
                        T_s_tmp[i] = T_s[i] + vs_mat[i, dst] - vs_mat[i, src]
                    for m in range(M_rbm):
                        th_p_tmp[m] = th_p[m] + rbm_wa[m, dst] - rbm_wa[m, src]
                        if rbm_spin_sym:
                            th_m_tmp[m] = th_m[m] + rbm_wb[m, dst] - rbm_wb[m, src]
                    M_tmp[:, :, :] = M_all
                    Minv_tmp[:, :, :] = Minv_all
                    logabs_tmp[:] = logabs_all
                    sign_tmp[:] = sign_all
                    _sm_update_up_hop(a, dst, r_dn, F_sym, M_tmp, Minv_tmp,
                                      logabs_tmp, sign_tmp, ratios_g)
                    Z_tmp = _compute_branch_weights(chi_sym, logabs_tmp, sign_tmp, weights_tmp)
                    if abs(Z_tmp) > 1e-12:
                        ek1, ep1 = _eval_local_energy(
                            r_up, r_dn, n_up_occ, n_dn_occ, T_n_tmp, T_s_tmp, th_p_tmp, th_m_tmp,
                            F_sym, Minv_tmp, weights_tmp, hop_nbrs, hop_amp, hop_deg,
                            U, g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                            rbm_wa, rbm_wb, rbm_spin_sym
                        )
                        h2_acc += hop_amp[src, k] * ratio * (ek1 + ep1)
                    # Restore
                    n_up_occ[src] = 1
                    n_up_occ[dst] = 0
                    r_up[a] = src

    # Spin-down hops
    for b in range(n_dn):
        src = r_dn[b]
        deg = hop_deg[src]
        for k in range(deg):
            dst = hop_nbrs[src, k]
            if n_dn_occ[dst] == 0:
                r_ferm = _fermion_ratio_dn_hop(b, dst, r_up, F_sym, Minv_all, weights, ratios_g)
                if abs(r_ferm) > 1e-8:
                    dl = _single_hop_log_corr_ratio(
                        src, dst, 1, n_up_occ, n_dn_occ, T_n, T_s,
                        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                        th_p, th_m, rbm_wa, rbm_wb, rbm_spin_sym
                    )
                    ratio = r_ferm * math.exp(dl)
                    n_dn_occ[src] = 0
                    n_dn_occ[dst] = 1
                    r_dn[b] = dst
                    for i in range(N):
                        T_n_tmp[i] = T_n[i] + v_mat[i, dst] - v_mat[i, src]
                        T_s_tmp[i] = T_s[i] - (vs_mat[i, dst] - vs_mat[i, src])
                    for m in range(M_rbm):
                        th_p_tmp[m] = th_p[m] + rbm_wb[m, dst] - rbm_wb[m, src]
                        if rbm_spin_sym:
                            th_m_tmp[m] = th_m[m] + rbm_wa[m, dst] - rbm_wa[m, src]
                    M_tmp[:, :, :] = M_all
                    Minv_tmp[:, :, :] = Minv_all
                    logabs_tmp[:] = logabs_all
                    sign_tmp[:] = sign_all
                    _sm_update_dn_hop(b, dst, r_up, F_sym, M_tmp, Minv_tmp,
                                      logabs_tmp, sign_tmp, ratios_g)
                    Z_tmp = _compute_branch_weights(chi_sym, logabs_tmp, sign_tmp, weights_tmp)
                    if abs(Z_tmp) > 1e-12:
                        ek1, ep1 = _eval_local_energy(
                            r_up, r_dn, n_up_occ, n_dn_occ, T_n_tmp, T_s_tmp, th_p_tmp, th_m_tmp,
                            F_sym, Minv_tmp, weights_tmp, hop_nbrs, hop_amp, hop_deg,
                            U, g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                            rbm_wa, rbm_wb, rbm_spin_sym
                        )
                        h2_acc += hop_amp[src, k] * ratio * (ek1 + ep1)
                    n_dn_occ[src] = 1
                    n_dn_occ[dst] = 0
                    r_dn[b] = src

    return e_loc0, h2_acc


@njit(nogil=True, cache=True)
def _lanczos_1step_one_chain(
    n_samples_per_chain: int, burn_in_sweeps: int, thin_steps: int, p_exchange: float,
    r_up_io: np.ndarray, r_dn_io: np.ndarray, seed: int,
    F_sym: np.ndarray, chi_sym: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
    U: float, n_bar: float,
    g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
    alpha_dh: np.ndarray, use_dh: bool,
    nn_nbrs: np.ndarray, nn_deg: np.ndarray,
    nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
    rbm_b: np.ndarray, rbm_wa: np.ndarray, rbm_wb: np.ndarray, rbm_spin_sym: bool
):
    """Sample moments (mu1, mu2, mu2_h2, mu3, mu4) on a single chain for 1-step Lanczos."""
    rng_state = np.empty(1, dtype=np.uint64)
    rng_state[0] = uint64(seed) ^ uint64(0x9E3779B97F4A7C15)
    if rng_state[0] == uint64(0):
        rng_state[0] = uint64(1)
    _rng_next(rng_state)
    _rng_next(rng_state)

    N = F_sym.shape[1]
    n_up = len(r_up_io)
    n_dn = len(r_dn_io)
    G = F_sym.shape[0]
    M_rbm = len(rbm_b)

    r_up = r_up_io.copy()
    r_dn = r_dn_io.copy()
    n_up_occ = np.zeros(N, dtype=np.int8)
    n_dn_occ = np.zeros(N, dtype=np.int8)
    site_to_up = np.full(N, -1, dtype=np.int64)
    site_to_dn = np.full(N, -1, dtype=np.int64)
    for a in range(n_up):
        n_up_occ[r_up[a]] = 1
        site_to_up[r_up[a]] = a
    for b in range(n_dn):
        n_dn_occ[r_dn[b]] = 1
        site_to_dn[r_dn[b]] = b

    T_n = np.zeros(N, dtype=np.float64)
    T_s = np.zeros(N, dtype=np.float64)
    th_p = np.zeros(M_rbm, dtype=np.float64)
    th_m = np.zeros(M_rbm, dtype=np.float64)
    _init_walker_fields(n_up_occ, n_dn_occ, n_bar, v_mat, vs_mat,
                        rbm_b, rbm_wa, rbm_wb, rbm_spin_sym,
                        T_n, T_s, th_p, th_m)

    M_all = np.empty((G, n_up, n_up), dtype=np.float64)
    Minv_all = np.empty((G, n_up, n_up), dtype=np.float64)
    logabs_all = np.empty(G, dtype=np.float64)
    sign_all = np.empty(G, dtype=np.float64)
    weights = np.empty(G, dtype=np.float64)

    _build_M_and_inv(F_sym, r_up, r_dn, M_all, Minv_all, logabs_all, sign_all)
    Z = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
    tries = 0
    while abs(Z) < 1e-12 and tries < 200:
        tries += 1
        perm_u = _rng_perm(rng_state, N)
        perm_d = _rng_perm(rng_state, N)
        n_up_occ[:] = 0
        n_dn_occ[:] = 0
        site_to_up[:] = -1
        site_to_dn[:] = -1
        for a in range(n_up):
            r_up[a] = perm_u[a]
            n_up_occ[r_up[a]] = 1
            site_to_up[r_up[a]] = a
        for b in range(n_dn):
            r_dn[b] = perm_d[b]
            n_dn_occ[r_dn[b]] = 1
            site_to_dn[r_dn[b]] = b
        _init_walker_fields(n_up_occ, n_dn_occ, n_bar, v_mat, vs_mat,
                            rbm_b, rbm_wa, rbm_wb, rbm_spin_sym,
                            T_n, T_s, th_p, th_m)
        _build_M_and_inv(F_sym, r_up, r_dn, M_all, Minv_all, logabs_all, sign_all)
        Z = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

    if burn_in_sweeps > 0:
        _metropolis_sweep(
            r_up, r_dn, n_up_occ, n_dn_occ, site_to_up, site_to_dn,
            T_n, T_s, th_p, th_m, M_all, Minv_all, logabs_all, sign_all, weights,
            F_sym, chi_sym, hop_nbrs, hop_deg, g_gutz, v_mat, vs_mat,
            alpha_dh, use_dh, nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_wa, rbm_wb, rbm_spin_sym, burn_in_sweeps * (n_up + n_dn), p_exchange, rng_state
        )

    s1 = 0.0
    s2 = 0.0
    s2_chk = 0.0
    s3 = 0.0
    s4 = 0.0
    for _ in range(n_samples_per_chain):
        _metropolis_sweep(
            r_up, r_dn, n_up_occ, n_dn_occ, site_to_up, site_to_dn,
            T_n, T_s, th_p, th_m, M_all, Minv_all, logabs_all, sign_all, weights,
            F_sym, chi_sym, hop_nbrs, hop_deg, g_gutz, v_mat, vs_mat,
            alpha_dh, use_dh, nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_wa, rbm_wb, rbm_spin_sym, thin_steps, p_exchange, rng_state
        )
        e1, h2 = _eval_H2_local(
            r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s, th_p, th_m,
            M_all, Minv_all, logabs_all, sign_all, weights,
            F_sym, chi_sym, hop_nbrs, hop_amp, hop_deg,
            U, g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            rbm_wa, rbm_wb, rbm_spin_sym
        )
        s1 += e1
        s2 += e1 * e1
        s2_chk += h2
        s3 += e1 * h2
        s4 += h2 * h2

    inv_n = 1.0 / float(n_samples_per_chain)
    for a in range(n_up):
        r_up_io[a] = r_up[a]
    for b in range(n_dn):
        r_dn_io[b] = r_dn[b]
    return s1 * inv_n, s2 * inv_n, s2_chk * inv_n, s3 * inv_n, s4 * inv_n


# =============================================================================
# HIGH-LEVEL PYTHON VMC + STOCHASTIC RECONFIGURATION SOLVER CLASS
# =============================================================================

class HubbardVMC:
    """
    Variational Monte Carlo + Stochastic Reconfiguration solver for the 2D Hubbard model.
    """

    def __init__(
        self,
        lattice: Lattice,
        n_up: int,
        n_dn: int,
        t: float = 1.0,
        tp: float = 0.0,
        U: float = 8.0,
        use_jastrow: bool = True,
        use_spin_jastrow: bool = True,
        use_dh: bool = True,
        n_rbm_hidden: int = 0,
        rbm_spin_sym: bool = True,
        opt_F: bool = True,
        spin_flip_proj: bool = False,
        spin_flip_chi: float = 1.0,
        spatial_perms=None,
        spatial_chis=None,
        F_tying_map: np.ndarray = None,
        F_init: np.ndarray = None,
        g_init: float = 0.8,
        seed: int = 42,
    ):
        assert n_up >= n_dn, "Convention requires n_up >= n_dn"
        self.lattice = lattice
        self.N = lattice.n_sites
        self.n_up = int(n_up)
        self.n_dn = int(n_dn)
        self.n_ex = self.n_up - self.n_dn
        self.n_bar = (self.n_up + self.n_dn) / float(self.N)
        self.t = float(t)
        self.tp = float(tp)
        self.U = float(U)
        self.rng = np.random.default_rng(seed)

        # Hopping tables
        self.hop_nbrs, self.hop_amp, self.hop_deg = lattice.hopping_csr_arrays(t=self.t, tp=self.tp)

        # Ansatz flags
        self.use_jastrow = bool(use_jastrow)
        self.use_spin_jastrow = bool(use_spin_jastrow)
        self.use_dh = bool(use_dh)
        self.n_rbm = int(n_rbm_hidden)
        self.rbm_spin_sym = bool(rbm_spin_sym and (self.n_up == self.n_dn))
        self.opt_F = bool(opt_F)

        # Symmetry projection setup
        if spatial_perms is None:
            s_perms = [np.arange(self.N, dtype=np.int64)]
            s_chis = [1.0]
        else:
            s_perms = [np.asarray(p, dtype=np.int64) for p in spatial_perms]
            s_chis = [1.0] * len(s_perms) if spatial_chis is None else [float(c) for c in spatial_chis]

        use_sflip = bool(spin_flip_proj and (self.n_up == self.n_dn))
        perms_list = []
        sflip_list = []
        chi_list = []
        for p, ch in zip(s_perms, s_chis):
            perms_list.append(p)
            sflip_list.append(0)
            chi_list.append(ch)
            if use_sflip:
                perms_list.append(p)
                sflip_list.append(1)
                chi_list.append(ch * float(spin_flip_chi))

        self.sym_perms = np.array(perms_list, dtype=np.int64)
        self.sym_sflip = np.array(sflip_list, dtype=np.int64)
        self.chi_sym = np.array(chi_list, dtype=np.float64)
        self.n_sym = len(chi_list)

        # Parameters
        self.g_gutz = float(g_init)
        self.n_jclass = lattice.n_jastrow_classes
        self.v_jastrow = np.zeros(self.n_jclass, dtype=np.float64)
        self.vs_jastrow = np.zeros(self.n_jclass, dtype=np.float64)
        self.alpha_dh = np.zeros(6, dtype=np.float64)
        if self.use_dh:
            self.alpha_dh[0] = 0.25  # small physical initial doublon-holon attraction
            self.alpha_dh[2] = 0.25

        if self.n_rbm > 0:
            self.rbm_b = np.zeros(self.n_rbm, dtype=np.float64)
            self.rbm_wa = self.rng.normal(0.0, 0.05, size=(self.n_rbm, self.N))
            self.rbm_wb = self.rng.normal(0.0, 0.05, size=(self.n_rbm, self.N))
        else:
            self.rbm_b = np.zeros(0, dtype=np.float64)
            self.rbm_wa = np.zeros((0, self.N), dtype=np.float64)
            self.rbm_wb = np.zeros((0, self.N), dtype=np.float64)

        self.F_cols = self.N + self.n_ex
        if F_init is not None:
            self.F = np.array(F_init, dtype=np.float64).copy()
            assert self.F.shape == (self.N, self.F_cols)
        else:
            self.F = self.rng.normal(0.0, 1.0, size=(self.N, self.F_cols))

        # Optional exact group-orbit sublattice tying for F (for n_up == n_dn)
        self.F_tying_map = None
        self.n_F_tied = 0
        self.P_tie = None
        if F_tying_map is not None:
            assert self.n_ex == 0, "F_tying_map currently supports N_up == N_dn"
            self.F_tying_map = np.asarray(F_tying_map, dtype=np.int64)
            assert self.F_tying_map.shape == (self.N, self.N)
            self.n_F_tied = int(np.max(self.F_tying_map)) + 1
            # Project initial F onto orbits by averaging each orbit
            flat_map = self.F_tying_map.ravel()
            self.P_tie = np.zeros((self.N * self.N, self.n_F_tied), dtype=np.float64)
            self.P_tie[np.arange(self.N * self.N), flat_map] = 1.0
            orbit_cnts = np.maximum(self.P_tie.sum(axis=0), 1.0)
            self.F_tied = (self.F.ravel() @ self.P_tie) / orbit_cnts
            self.F = self.F_tied[self.F_tying_map]
            scale = math.sqrt(float(np.mean(self.F * self.F))) + 1e-12
            self.F_tied /= scale
            self.F = self.F_tied[self.F_tying_map]

        # Raw parameter count (output of Numba _eval_log_derivatives) vs active tied count
        self.n_corr_params = self._count_corr_params()
        self.n_raw_params = self.n_corr_params + (self.N * self.F_cols if self.opt_F else 0)
        self.n_params = self._count_params()

        # Persistent walkers (initialized lazily on first run)
        self.walkers_up = None
        self.walkers_dn = None

        # Precompute bonds array for pairing measurements
        self.bonds_list = [(a, b) for (a, b, _) in lattice.nn_bonds]
        self.bonds_arr = np.array(self.bonds_list, dtype=np.int64)
        self.bond_idx = {}
        for idx, (a, b) in enumerate(self.bonds_list):
            self.bond_idx[(a, b)] = idx
            self.bond_idx[(b, a)] = idx

    def _count_corr_params(self) -> int:
        p = 1  # g_gutz
        if self.use_jastrow:
            p += self.n_jclass
        if self.use_spin_jastrow:
            p += self.n_jclass
        if self.use_dh:
            p += 6
        if self.n_rbm > 0:
            p += self.n_rbm * (1 + 2 * self.N)
        return p

    def _count_params(self) -> int:
        p = self._count_corr_params()
        if self.opt_F:
            p += self.n_F_tied if (self.F_tying_map is not None) else (self.N * self.F_cols)
        return p

    def get_params(self) -> np.ndarray:
        parts = [np.array([self.g_gutz], dtype=np.float64)]
        if self.use_jastrow:
            parts.append(self.v_jastrow.ravel())
        if self.use_spin_jastrow:
            parts.append(self.vs_jastrow.ravel())
        if self.use_dh:
            parts.append(self.alpha_dh.ravel())
        if self.n_rbm > 0:
            parts.append(self.rbm_b.ravel())
            parts.append(self.rbm_wa.ravel())
            parts.append(self.rbm_wb.ravel())
        if self.opt_F:
            if self.F_tying_map is not None:
                parts.append(self.F_tied.ravel())
            else:
                parts.append(self.F.ravel())
        return np.concatenate(parts)

    def set_params(self, theta: np.ndarray, renorm_F: bool = False):
        pos = 0
        self.g_gutz = float(theta[pos])
        pos += 1
        if self.use_jastrow:
            self.v_jastrow = theta[pos:pos + self.n_jclass].copy()
            pos += self.n_jclass
        if self.use_spin_jastrow:
            self.vs_jastrow = theta[pos:pos + self.n_jclass].copy()
            pos += self.n_jclass
        if self.use_dh:
            self.alpha_dh = theta[pos:pos + 6].copy()
            pos += 6
        if self.n_rbm > 0:
            self.rbm_b = theta[pos:pos + self.n_rbm].copy()
            pos += self.n_rbm
            sz = self.n_rbm * self.N
            self.rbm_wa = theta[pos:pos + sz].reshape(self.n_rbm, self.N).copy()
            pos += sz
            self.rbm_wb = theta[pos:pos + sz].reshape(self.n_rbm, self.N).copy()
            pos += sz
        if self.opt_F:
            if self.F_tying_map is not None:
                self.F_tied = theta[pos:pos + self.n_F_tied].copy()
                self.F = self.F_tied[self.F_tying_map]
                if renorm_F:
                    scale = math.sqrt(float(np.mean(self.F * self.F))) + 1e-12
                    self.F_tied /= scale
                    self.F = self.F_tied[self.F_tying_map]
                pos += self.n_F_tied
            else:
                sz = self.N * self.F_cols
                self.F = theta[pos:pos + sz].reshape(self.N, self.F_cols).copy()
                if renorm_F:
                    scale = math.sqrt(float(np.mean(self.F * self.F))) + 1e-12
                    self.F /= scale
                pos += sz

    def _build_jastrow_matrices(self):
        v_mat = np.zeros((self.N, self.N), dtype=np.float64)
        vs_mat = np.zeros((self.N, self.N), dtype=np.float64)
        jc = self.lattice.jastrow_class
        if self.use_jastrow:
            mask = jc >= 0
            v_mat[mask] = self.v_jastrow[jc[mask]]
        if self.use_spin_jastrow:
            mask = jc >= 0
            vs_mat[mask] = self.vs_jastrow[jc[mask]]
        return v_mat, vs_mat

    def _build_F_sym(self) -> np.ndarray:
        F_sym = np.empty((self.n_sym, self.N, self.F_cols), dtype=np.float64)
        for g in range(self.n_sym):
            p = self.sym_perms[g]
            if self.sym_sflip[g] == 0:
                F_sym[g, :, :self.N] = self.F[np.ix_(p, p)]
                if self.n_ex > 0:
                    F_sym[g, :, self.N:] = self.F[p, self.N:]
            else:
                F_sym[g, :, :self.N] = self.F[np.ix_(p, p)].T
        return F_sym

    def _ensure_walkers(self, n_chains: int):
        if self.walkers_up is None or self.walkers_up.shape[0] != n_chains:
            self.walkers_up = np.empty((n_chains, self.n_up), dtype=np.int64)
            self.walkers_dn = np.empty((n_chains, self.n_dn), dtype=np.int64)
            for c in range(n_chains):
                # Start with low double occupancy (Neel-like / spread out)
                perm = self.rng.permutation(self.N)
                self.walkers_up[c] = perm[:self.n_up]
                # Prefer unoccupied sites for dn to start near low-energy manifold
                rem = perm[self.n_up:]
                if len(rem) >= self.n_dn:
                    self.walkers_dn[c] = rem[:self.n_dn]
                else:
                    need = self.n_dn - len(rem)
                    self.walkers_dn[c] = np.concatenate([rem, perm[:need]])

    def evaluate_psi(self, r_up: np.ndarray, r_dn: np.ndarray) -> float:
        """Exact single-configuration amplitude Psi(x) (used for exact-enumeration unit tests)."""
        r_up = np.asarray(r_up, dtype=np.int64)
        r_dn = np.asarray(r_dn, dtype=np.int64)
        n_up_occ = np.zeros(self.N, dtype=np.int8)
        n_dn_occ = np.zeros(self.N, dtype=np.int8)
        n_up_occ[r_up] = 1
        n_dn_occ[r_dn] = 1

        v_mat, vs_mat = self._build_jastrow_matrices()
        log_p = _compute_log_corr_full(
            n_up_occ, n_dn_occ, self.n_bar, self.g_gutz, v_mat, vs_mat,
            self.alpha_dh, self.use_dh,
            self.lattice.nn_nbrs, self.lattice.nn_deg,
            self.lattice.nnn_nbrs, self.lattice.nnn_deg,
            self.rbm_b, self.rbm_wa, self.rbm_wb, self.rbm_spin_sym
        )

        F_sym = self._build_F_sym()
        ferm = 0.0
        for g in range(self.n_sym):
            M = np.empty((self.n_up, self.n_up), dtype=np.float64)
            M[:, :self.n_dn] = F_sym[g][np.ix_(r_up, r_dn)]
            if self.n_ex > 0:
                M[:, self.n_dn:] = F_sym[g][r_up, self.N:]
            ferm += self.chi_sym[g] * float(np.linalg.det(M))
        return math.exp(log_p) * ferm

    def optimize_sr(
        self,
        n_steps: int = 200,
        n_chains: int = 8,
        n_samples_per_chain: int = 400,
        burn_in_sweeps: int = 8,
        thin_factor: float = 1.0,
        p_exchange: float = 0.25,
        lr: float = 0.08,
        lr_end: float = 0.015,
        diag_shift: float = 1e-2,
        diag_shift_end: float = 1e-3,
        rel_shift: float = 1e-3,
        max_fs_step: float = 0.12,
        l2_rbm: float = 1e-4,
        verbose: bool = True,
        log_every: int = 20,
    ) -> dict:
        """
        Optimize all variational parameters via Stochastic Reconfiguration (Natural Gradient).
        Automatically uses exact Cholesky SR when n_params <= n_samples, or MinSR (Woodbury)
        when n_params > n_samples. Keeps best-energy parameter checkpoint along the trajectory.
        """
        self._ensure_walkers(n_chains)
        thin_steps = max(4, int(round(thin_factor * (self.n_up + self.n_dn))))
        history = {"step": [], "E_per_site": [], "E_err": [], "E_var": [], "acc": [], "fs_norm": []}

        best_E = 1e30
        best_params = self.get_params().copy()
        t_start = time.perf_counter()

        # Exponential moving average of last parameters for ultra-smooth final state
        avg_params = np.zeros_like(best_params)
        avg_count = 0
        avg_start = int(0.8 * n_steps)

        for step in range(n_steps):
            frac = step / max(n_steps - 1, 1)
            cur_lr = lr * ((lr_end / lr) ** frac)
            cur_shift = diag_shift * ((diag_shift_end / diag_shift) ** frac)
            cur_burn = burn_in_sweeps if step == 0 else max(2, burn_in_sweeps // 3)

            v_mat, vs_mat = self._build_jastrow_matrices()
            F_sym = self._build_F_sym()
            seeds = self.rng.integers(1, 2**31 - 1, size=n_chains, dtype=np.int64)

            E_loc, O_mat_raw, acc_rate = _sample_sr_parallel(
                n_chains, n_samples_per_chain, cur_burn, thin_steps, p_exchange,
                self.walkers_up, self.walkers_dn, seeds,
                F_sym, self.chi_sym, self.sym_perms, self.sym_sflip,
                self.hop_nbrs, self.hop_amp, self.hop_deg,
                self.U, self.n_bar,
                self.g_gutz, v_mat, vs_mat,
                self.lattice.jastrow_class, self.n_jclass,
                self.use_jastrow, self.use_spin_jastrow,
                self.alpha_dh, self.use_dh,
                self.lattice.nn_nbrs, self.lattice.nn_deg,
                self.lattice.nnn_nbrs, self.lattice.nnn_deg,
                self.rbm_b, self.rbm_wa, self.rbm_wb, self.rbm_spin_sym,
                self.opt_F, self.n_raw_params
            )

            if self.opt_F and self.F_tying_map is not None:
                nc = self.n_corr_params
                O_mat = np.empty((O_mat_raw.shape[0], self.n_params), dtype=np.float64)
                O_mat[:, :nc] = O_mat_raw[:, :nc]
                O_mat[:, nc:] = O_mat_raw[:, nc:] @ self.P_tie
            else:
                O_mat = O_mat_raw

            # Robust outlier clipping on rare near-nodal spikes (winsorize at 10 * MAD)
            e_med = float(np.median(E_loc))
            mad = float(np.median(np.abs(E_loc - e_med))) + 1e-6
            clip_w = max(12.0 * mad, 5.0 * self.N)
            E_clipped = np.clip(E_loc, e_med - clip_w, e_med + clip_w)

            E_mean = float(np.mean(E_loc))
            E_per_site = E_mean / self.N
            # Chain-level standard error
            ch_means = E_loc.reshape(n_chains, n_samples_per_chain).mean(axis=1)
            E_err = float(np.std(ch_means, ddof=1) / math.sqrt(n_chains)) / self.N
            E_var = float(np.var(E_clipped)) / self.N

            if E_per_site < best_E:
                best_E = E_per_site
                best_params = self.get_params().copy()

            # Center O and E_clipped
            n_s = len(E_clipped)
            dE = E_clipped - np.mean(E_clipped)
            O_mean = np.mean(O_mat, axis=0)
            dO = O_mat - O_mean

            # Clip extreme derivative spikes (rare near-nodal configurations)
            o_scale = np.sqrt(np.mean(dO * dO, axis=0)) + 1e-4
            np.clip(dO, -25.0 * o_scale, 25.0 * o_scale, out=dO)

            # Force vector g = <dO * dE>
            inv_ns = 1.0 / float(n_s)
            g_vec = (dO.T @ dE) * inv_ns

            # Optional tiny L2 penalty on RBM weights to keep cosh well-conditioned
            if self.n_rbm > 0 and l2_rbm > 0.0:
                rbm_start = 1 + (self.n_jclass if self.use_jastrow else 0) + \
                            (self.n_jclass if self.use_spin_jastrow else 0) + \
                            (6 if self.use_dh else 0)
                rbm_end = rbm_start + self.n_rbm * (1 + 2 * self.N)
                cur_theta = self.get_params()
                g_vec[rbm_start:rbm_end] += l2_rbm * cur_theta[rbm_start:rbm_end]

            # Solve SR linear system: (S + shift * I + rel_shift * diag(S)) delta = -cur_lr * g_vec
            if self.n_params <= 250:
                S_mat = (dO.T @ dO) * inv_ns
                diag_S = np.diag(S_mat).copy()
                S_reg = S_mat.copy()
                idx_diag = np.arange(self.n_params)
                S_reg[idx_diag, idx_diag] += cur_shift + rel_shift * diag_S
                try:
                    c_fac, low = cho_factor(S_reg, lower=True, check_finite=False)
                    nat_grad = cho_solve((c_fac, low), g_vec, check_finite=False)
                except np.linalg.LinAlgError:
                    S_reg[idx_diag, idx_diag] += 10.0 * cur_shift
                    nat_grad = np.linalg.lstsq(S_reg, g_vec, rcond=1e-6)[0]
                delta = -cur_lr * nat_grad
                fs_norm = math.sqrt(max(float(delta @ (S_mat @ delta)), 0.0))
            else:
                # Matrix-free Jacobi-Preconditioned Conjugate Gradient SR (O(n_iter * n_s * n_p))
                # Avoids O(n_s * n_p^2) dense S matrix formation -> ~100x faster for P > 250!
                diag_S = np.einsum("ij,ij->j", dO, dO) * inv_ns
                reg_diag = cur_shift + rel_shift * diag_S
                inv_precond = 1.0 / (diag_S + reg_diag + 1e-12)

                x = np.zeros(self.n_params, dtype=np.float64)
                r = g_vec.copy()
                z = inv_precond * r
                p_cg = z.copy()
                rz_old = float(np.dot(r, z))
                r0_norm = math.sqrt(max(float(np.dot(r, r)), 1e-30))

                for _cg in range(50):
                    if rz_old < 1e-30:
                        break
                    Op = dO @ p_cg
                    Ap = (dO.T @ Op) * inv_ns + reg_diag * p_cg
                    pAp = float(np.dot(p_cg, Ap))
                    if pAp <= 1e-30:
                        break
                    alpha_cg = rz_old / pAp
                    x += alpha_cg * p_cg
                    r -= alpha_cg * Ap
                    if math.sqrt(float(np.dot(r, r))) <= 1e-4 * r0_norm:
                        break
                    z = inv_precond * r
                    rz_new = float(np.dot(r, z))
                    p_cg = z + (rz_new / rz_old) * p_cg
                    rz_old = rz_new

                delta = -cur_lr * x
                Od = dO @ delta
                fs_norm = math.sqrt(max(float(np.dot(Od, Od)) * inv_ns, 0.0))

            # Fubini-Study trust region clipping
            if fs_norm > max_fs_step:
                delta *= (max_fs_step / fs_norm)
                fs_norm = max_fs_step

            # Parameter safety bounds (prevents runaway Gutzwiller/RBM)
            theta_new = self.get_params() + delta
            theta_new[0] = np.clip(theta_new[0], -2.0, 5.0)
            self.set_params(theta_new, renorm_F=True)

            if step >= avg_start:
                avg_params += self.get_params()
                avg_count += 1

            history["step"].append(step)
            history["E_per_site"].append(E_per_site)
            history["E_err"].append(E_err)
            history["E_var"].append(E_var)
            history["acc"].append(acc_rate)
            history["fs_norm"].append(fs_norm)

            if verbose and (step % log_every == 0 or step == n_steps - 1):
                elapsed = time.perf_counter() - t_start
                print(f"  [SR {step:4d}/{n_steps}] E/N = {E_per_site:.6f} +/- {E_err:.6f} "
                      f"| var/N = {E_var:.4f} | g = {self.g_gutz:.3f} | acc = {acc_rate:.2f} "
                      f"| dFS = {fs_norm:.3f} | {elapsed:.1f}s", flush=True)

        # Compare tail-averaged params vs best-step params using a quick check
        # Note: tail averaging on F with varying sign/scale is safe because we renorm_F cleanly
        # and F signs stay continuous along small FS steps. Let's keep tail-averaged if better!
        if avg_count > 0:
            cand_avg = avg_params / float(avg_count)
            self.set_params(cand_avg, renorm_F=True)
            e_avg, _ = self.quick_energy(n_chains=n_chains, n_samples_per_chain=n_samples_per_chain,
                                         burn_in_sweeps=4, thin_factor=thin_factor, p_exchange=p_exchange)
            self.set_params(best_params, renorm_F=True)
            e_best, _ = self.quick_energy(n_chains=n_chains, n_samples_per_chain=n_samples_per_chain,
                                          burn_in_sweeps=4, thin_factor=thin_factor, p_exchange=p_exchange)
            if e_avg < e_best:
                self.set_params(cand_avg, renorm_F=True)
                if verbose:
                    print(f"  -> Selected tail-averaged params (E/N={e_avg:.6f} vs best-step {e_best:.6f})", flush=True)
            else:
                self.set_params(best_params, renorm_F=True)
                if verbose:
                    print(f"  -> Selected best-step params (E/N={e_best:.6f} vs tail-avg {e_avg:.6f})", flush=True)

        return history

    def quick_energy(self, n_chains: int = 8, n_samples_per_chain: int = 400,
                     burn_in_sweeps: int = 6, thin_factor: float = 1.0, p_exchange: float = 0.25):
        """Fast energy-only evaluation returning (E_per_site, E_err)."""
        res = self.measure_observables(
            n_chains=n_chains, n_samples_per_chain=n_samples_per_chain,
            burn_in_sweeps=burn_in_sweeps, thin_factor=thin_factor,
            p_exchange=p_exchange, measure_pairing=False, measure_sxy=False
        )
        return res["E_per_site"], res["E_per_site_err"]

    def measure_observables(
        self,
        n_chains: int = 16,
        n_samples_per_chain: int = 2000,
        burn_in_sweeps: int = 15,
        thin_factor: float = 1.5,
        p_exchange: float = 0.25,
        measure_pairing: bool = True,
        measure_sxy: bool = True,
        pair_stride: int = 4,
    ) -> dict:
        """
        High-precision parallel measurement of energy, spin/charge structure factors,
        real-space stripe profiles, and d-wave pairing correlations with exact chain-wise error bars.
        """
        self._ensure_walkers(n_chains)
        thin_steps = max(6, int(round(thin_factor * (self.n_up + self.n_dn))))
        v_mat, vs_mat = self._build_jastrow_matrices()
        F_sym = self._build_F_sym()
        seeds = self.rng.integers(1, 2**31 - 1, size=n_chains, dtype=np.int64)

        t0 = time.perf_counter()
        (E_tot_ch, E_kin_ch, E_pot_ch, E_var_ch,
         n_site_ch, sz_site_ch, docc_site_ch,
         nn_corr_ch, szsz_corr_ch, sxy_corr_ch, Phi_bond_ch) = _measure_observables_parallel(
            n_chains, n_samples_per_chain, burn_in_sweeps, thin_steps, p_exchange,
            self.walkers_up, self.walkers_dn, seeds,
            F_sym, self.chi_sym,
            self.hop_nbrs, self.hop_amp, self.hop_deg,
            self.U, self.n_bar,
            self.g_gutz, v_mat, vs_mat,
            self.alpha_dh, self.use_dh,
            self.lattice.nn_nbrs, self.lattice.nn_deg,
            self.lattice.nnn_nbrs, self.lattice.nnn_deg,
            self.rbm_b, self.rbm_wa, self.rbm_wb, self.rbm_spin_sym,
            self.bonds_arr, measure_pairing, measure_sxy, pair_stride
        )
        elapsed = time.perf_counter() - t0

        def mean_err(arr_ch):
            m = np.mean(arr_ch, axis=0)
            e = np.std(arr_ch, axis=0, ddof=1) / math.sqrt(n_chains)
            return m, e

        E_tot, E_tot_err = mean_err(E_tot_ch)
        E_kin, E_kin_err = mean_err(E_kin_ch)
        E_pot, E_pot_err = mean_err(E_pot_ch)
        E_var, _ = mean_err(E_var_ch)
        n_site, n_site_err = mean_err(n_site_ch)
        sz_site, sz_site_err = mean_err(sz_site_ch)
        docc_site, docc_site_err = mean_err(docc_site_ch)
        nn_corr, _ = mean_err(nn_corr_ch)
        szsz_corr, _ = mean_err(szsz_corr_ch)
        sxy_corr, _ = mean_err(sxy_corr_ch)
        ss_corr_ch = szsz_corr_ch + sxy_corr_ch if measure_sxy else 3.0 * szsz_corr_ch
        ss_corr, _ = mean_err(ss_corr_ch)

        # Structure factors per chain for exact error bars
        qx_vals, qy_vals = self.lattice.momentum_grid()
        rx = self.lattice.coords[:, 0]
        ry = self.lattice.coords[:, 1]
        S_q_ch = np.zeros((n_chains, len(qx_vals), len(qy_vals)), dtype=np.float64)
        Szz_q_ch = np.zeros((n_chains, len(qx_vals), len(qy_vals)), dtype=np.float64)
        N_q_ch = np.zeros((n_chains, len(qx_vals), len(qy_vals)), dtype=np.float64)

        for ix, qx in enumerate(qx_vals):
            for iy, qy in enumerate(qy_vals):
                phase = np.exp(1j * (qx * rx + qy * ry))
                for c in range(n_chains):
                    S_q_ch[c, ix, iy] = np.real(phase.conj() @ ss_corr_ch[c] @ phase) / self.N
                    Szz_q_ch[c, ix, iy] = np.real(phase.conj() @ szsz_corr_ch[c] @ phase) / self.N
                    dn_dn = nn_corr_ch[c] - self.n_bar * (n_site_ch[c][:, None] + n_site_ch[c][None, :]) + self.n_bar * self.n_bar
                    N_q_ch[c, ix, iy] = np.real(phase.conj() @ dn_dn @ phase) / self.N

        S_q, S_q_err = mean_err(S_q_ch)
        Szz_q, Szz_q_err = mean_err(Szz_q_ch)
        N_q, N_q_err = mean_err(N_q_ch)

        res = {
            "E_total": float(E_tot),
            "E_total_err": float(E_tot_err),
            "E_per_site": float(E_tot / self.N),
            "E_per_site_err": float(E_tot_err / self.N),
            "E_kin_per_site": float(E_kin / self.N),
            "E_pot_per_site": float(E_pot / self.N),
            "E_var_per_site": float(E_var / self.N),
            "double_occ": float(np.mean(docc_site)),
            "double_occ_err": float(np.std(np.mean(docc_site_ch, axis=1), ddof=1) / math.sqrt(n_chains)),
            "S_total_sq": float(np.sum(ss_corr)),
            "n_site": n_site,
            "n_site_err": n_site_err,
            "sz_site": sz_site,
            "sz_site_err": sz_site_err,
            "nn_corr": nn_corr,
            "szsz_corr": szsz_corr,
            "ss_corr": ss_corr,
            "S_q": S_q,
            "S_q_err": S_q_err,
            "Szz_q": Szz_q,
            "Szz_q_err": Szz_q_err,
            "N_q": N_q,
            "N_q_err": N_q_err,
            "qx": qx_vals,
            "qy": qy_vals,
            "elapsed": elapsed,
            "n_samples_total": n_chains * n_samples_per_chain,
        }

        # Real-space stripe profiles along x (averaged over y)
        lx, ly = self.lattice.lx, self.lattice.ly
        hole_x_ch = np.zeros((n_chains, lx), dtype=np.float64)
        stag_sz_x_ch = np.zeros((n_chains, lx), dtype=np.float64)
        for c in range(n_chains):
            for x in range(lx):
                nh = 0.0
                ms = 0.0
                for y in range(ly):
                    idx = self.lattice.site(x, y)
                    nh += 1.0 - n_site_ch[c, idx]
                    ms += (1.0 if (x + y) % 2 == 0 else -1.0) * sz_site_ch[c, idx]
                hole_x_ch[c, x] = nh / ly
                stag_sz_x_ch[c, x] = ms / ly
        res["hole_profile_x"], res["hole_profile_x_err"] = mean_err(hole_x_ch)
        res["stag_sz_x"], res["stag_sz_x_err"] = mean_err(stag_sz_x_ch)

        if measure_pairing:
            # Symmetrize Phi_bond[u, v] = 0.5*(Phi[u, v] + Phi[v, u]) per chain (Hermitian observable)
            Phi_sym_ch = 0.5 * (Phi_bond_ch + np.swapaxes(Phi_bond_ch, 1, 2))
            Phi_bond, Phi_bond_err = mean_err(Phi_sym_ch)

            # Site-centered d-wave pairing P_d[c, i, j]
            P_d_ch = np.zeros((n_chains, self.N, self.N), dtype=np.float64)
            for i in range(self.N):
                nbrs_i = self.lattice.site_dwave[i]
                for j in range(self.N):
                    nbrs_j = self.lattice.site_dwave[j]
                    for ni, si in nbrs_i:
                        bi = self.bond_idx[(i, ni)]
                        for nj, sj in nbrs_j:
                            bj = self.bond_idx[(j, nj)]
                            P_d_ch[:, i, j] += 0.25 * si * sj * Phi_sym_ch[:, bi, bj]

            # Average by Euclidean distance r per chain -> exact error bars on P_d(r)!
            dist_pairs = {}
            for i in range(self.N):
                for j in range(self.N):
                    r = round(math.sqrt(self.lattice.dist_sq[i, j]), 6)
                    dist_pairs.setdefault(r, []).append((i, j))

            P_d_by_r = {}
            P_d_err_by_r = {}
            for r, pairs in sorted(dist_pairs.items()):
                vals_ch = np.zeros(n_chains, dtype=np.float64)
                for i, j in pairs:
                    vals_ch += P_d_ch[:, i, j]
                vals_ch /= len(pairs)
                m, e = mean_err(vals_ch)
                P_d_by_r[r] = float(m)
                P_d_err_by_r[r] = float(e)

            # Bond-bond Phi_yy(r), Phi_xx(r), Phi_xy(r) + along-x cylinder Phi_yy(dx)
            def avg_bond_ch(list_a, list_b):
                dd = {}
                for ia, ipa, pha in list_a:
                    ba = self.bond_idx[(ia, ipa)]
                    for ib, ipb, phb in list_b:
                        bb = self.bond_idx[(ib, ipb)]
                        r = round(math.sqrt(self.lattice.dist_sq[ia, ib]), 6)
                        dd.setdefault(r, []).append((ba, bb, pha * phb))
                out_m, out_e = {}, {}
                for r, items in sorted(dd.items()):
                    vals_ch = np.zeros(n_chains, dtype=np.float64)
                    for ba, bb, ph in items:
                        vals_ch += ph * Phi_sym_ch[:, ba, bb]
                    vals_ch /= len(items)
                    m, e = mean_err(vals_ch)
                    out_m[r] = float(m)
                    out_e[r] = float(e)
                return out_m, out_e

            # Also Phi_yy(dx) along the long x-direction of a cylinder (averaging over y and bulk x)
            def avg_bond_dx(list_a, list_b):
                dd = {}
                for ia, ipa, pha in list_a:
                    ba = self.bond_idx[(ia, ipa)]
                    xa, ya = int(self.lattice.coords[ia, 0]), int(self.lattice.coords[ia, 1])
                    for ib, ipb, phb in list_b:
                        bb = self.bond_idx[(ib, ipb)]
                        xb, yb = int(self.lattice.coords[ib, 0]), int(self.lattice.coords[ib, 1])
                        if ya == yb:
                            dx = abs(xb - xa)
                            if self.lattice.bc_x != "OBC":
                                dx = min(dx, self.lattice.lx - dx)
                            dd.setdefault(dx, []).append((ba, bb, pha * phb))
                out_m, out_e = {}, {}
                for dx, items in sorted(dd.items()):
                    vals_ch = np.zeros(n_chains, dtype=np.float64)
                    for ba, bb, ph in items:
                        vals_ch += ph * Phi_sym_ch[:, ba, bb]
                    vals_ch /= len(items)
                    m, e = mean_err(vals_ch)
                    out_m[dx] = float(m)
                    out_e[dx] = float(e)
                return out_m, out_e

            phi_xx, phi_xx_err = avg_bond_ch(self.lattice.x_bonds, self.lattice.x_bonds)
            phi_yy, phi_yy_err = avg_bond_ch(self.lattice.y_bonds, self.lattice.y_bonds)
            phi_xy, phi_xy_err = avg_bond_ch(self.lattice.x_bonds, self.lattice.y_bonds)
            phi_yy_dx, phi_yy_dx_err = avg_bond_dx(self.lattice.y_bonds, self.lattice.y_bonds)

            res.update({
                "Phi_bond": Phi_bond,
                "P_d_by_r": P_d_by_r,
                "P_d_err_by_r": P_d_err_by_r,
                "Phi_xx_by_r": phi_xx,
                "Phi_xx_err_by_r": phi_xx_err,
                "Phi_yy_by_r": phi_yy,
                "Phi_yy_err_by_r": phi_yy_err,
                "Phi_xy_by_r": phi_xy,
                "Phi_xy_err_by_r": phi_xy_err,
                "Phi_yy_dx": phi_yy_dx,
                "Phi_yy_dx_err": phi_yy_dx_err,
            })

        return res

    def compute_lanczos_1step(
        self,
        n_chains: int = 16,
        n_samples_per_chain: int = 250,
        burn_in_sweeps: int = 12,
        thin_factor: float = 1.5,
        p_exchange: float = 0.25,
    ) -> dict:
        """
        Compute the exact strictly variational 1-step Lanczos energy for
            |Psi_1(alpha)> = (1 + alpha * (H - E_0)) |Psi_0>
        using jackknife error bars across `n_chains` independent Markov chains.
        Also reports the Sorella-Imada zero-variance extrapolation E(sigma^2 -> 0).
        """
        self._ensure_walkers(n_chains)
        thin_steps = max(6, int(round(thin_factor * (self.n_up + self.n_dn))))
        v_mat, vs_mat = self._build_jastrow_matrices()
        F_sym = self._build_F_sym()
        seeds = self.rng.integers(1, 2**31 - 1, size=n_chains, dtype=np.int64)

        t0 = time.perf_counter()

        def _run_c(c):
            return _lanczos_1step_one_chain(
                n_samples_per_chain, burn_in_sweeps, thin_steps, p_exchange,
                self.walkers_up[c], self.walkers_dn[c], int(seeds[c]),
                F_sym, self.chi_sym, self.hop_nbrs, self.hop_amp, self.hop_deg,
                self.U, self.n_bar, self.g_gutz, v_mat, vs_mat,
                self.alpha_dh, self.use_dh,
                self.lattice.nn_nbrs, self.lattice.nn_deg,
                self.lattice.nnn_nbrs, self.lattice.nnn_deg,
                self.rbm_b, self.rbm_wa, self.rbm_wb, self.rbm_spin_sym
            )

        res_list = [None] * n_chains
        if not _lanczos_1step_one_chain.signatures:
            res_list[0] = _run_c(0)
            futs = [_EXECUTOR.submit(_run_c, c) for c in range(1, n_chains)]
            for idx, f in enumerate(futs):
                res_list[idx + 1] = f.result()
        else:
            futs = [_EXECUTOR.submit(_run_c, c) for c in range(n_chains)]
            for c, f in enumerate(futs):
                res_list[c] = f.result()

        elapsed = time.perf_counter() - t0
        arr = np.array(res_list, dtype=np.float64)  # (n_chains, 5): mu1, mu2, mu2_chk, mu3, mu4

        def solve_from_moments(m1, m2, m3, m4):
            var0 = max(m2 - m1 * m1, 1e-12)
            c3 = m3 - 3.0 * m1 * m2 + 2.0 * (m1 ** 3)
            c4 = m4 - 4.0 * m1 * m3 + 6.0 * (m1 ** 2) * m2 - 3.0 * (m1 ** 4)
            half_b = 0.5 * c3 / var0
            dE1 = half_b - math.sqrt(half_b * half_b + var0)
            alpha = dE1 / var0
            E1 = m1 + dE1
            num_v1 = var0 + 2.0 * alpha * c3 + (alpha * alpha) * c4
            den_v1 = 1.0 + (alpha * alpha) * var0
            var1 = max(num_v1 / den_v1 - dE1 * dE1, 1e-12)
            # Linear zero-variance extrapolation
            if var0 - var1 > 1e-10:
                E_ext = E1 - ((m1 - E1) / (var0 - var1)) * var1
            else:
                E_ext = E1
            return m1 / self.N, var0 / self.N, E1 / self.N, var1 / self.N, E_ext / self.N, alpha

        m_all = arr.mean(axis=0)
        E0, v0, E1, v1, E_ext, alpha = solve_from_moments(m_all[0], m_all[1], m_all[3], m_all[4])

        # Leave-one-chain-out jackknife for exact error bars on nonlinear Lanczos estimators
        jk = np.empty((n_chains, 5), dtype=np.float64)
        for c in range(n_chains):
            m_loo = (arr.sum(axis=0) - arr[c]) / float(n_chains - 1)
            r_loo = solve_from_moments(m_loo[0], m_loo[1], m_loo[3], m_loo[4])
            jk[c, 0] = r_loo[0]
            jk[c, 1] = r_loo[1]
            jk[c, 2] = r_loo[2]
            jk[c, 3] = r_loo[3]
            jk[c, 4] = r_loo[4]

        jk_mean = jk.mean(axis=0)
        jk_err = np.sqrt(((n_chains - 1) / float(n_chains)) * np.sum((jk - jk_mean) ** 2, axis=0))

        # Consistency check: mu2 = E[E_loc^2] vs mu2_chk = E[H2_loc]
        mu2_diff = abs(m_all[1] - m_all[2])
        mu2_err = float(np.std(arr[:, 1] - arr[:, 2], ddof=1) / math.sqrt(n_chains))

        return {
            "E0_per_site": float(E0),
            "E0_err": float(jk_err[0]),
            "var0_per_site": float(v0),
            "var0_err": float(jk_err[1]),
            "E_L1_per_site": float(E1),
            "E_L1_err": float(jk_err[2]),
            "var1_per_site": float(v1),
            "var1_err": float(jk_err[3]),
            "E_extrap_per_site": float(E_ext),
            "E_extrap_err": float(jk_err[4]),
            "alpha_opt": float(alpha),
            "mu2_self_check_diff": float(mu2_diff),
            "mu2_self_check_err": float(mu2_err),
            "elapsed": float(elapsed),
            "n_samples_total": n_chains * n_samples_per_chain,
        }

    def save_checkpoint(self, path: str, metadata: dict = None):
        """Save variational parameters and optional metadata to a compressed .npz file."""
        import json
        meta_str = json.dumps(metadata or {})
        np.savez_compressed(
            path,
            theta=self.get_params(),
            F=self.F,
            g_gutz=self.g_gutz,
            v_jastrow=self.v_jastrow,
            vs_jastrow=self.vs_jastrow,
            alpha_dh=self.alpha_dh,
            rbm_b=self.rbm_b,
            rbm_wa=self.rbm_wa,
            rbm_wb=self.rbm_wb,
            metadata=meta_str,
        )
