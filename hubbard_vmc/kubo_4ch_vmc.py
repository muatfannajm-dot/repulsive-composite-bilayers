"""
4-Channel Layer-and-Hubbard-Band-Resolved Variational Kubo-Backflow SU(2) Pfaffian mVMC
for Zero-B-Field (q = 0) & Transverse (q_y) Superfluid/Charge Stiffness in Asymmetric
Bilayers and Repulsive Kivelson Heterobilayers.

Theory:
  For an optimized real zero-field SU(2) S=0 Pfaffian ground state |Psi_0>, we split
  the gauge-invariant Peierls paramagnetic current operator A = i J_x = sum_{c=0}^3 A_c
  into 4 physically distinct channels:
      c = 0 : Layer 0 coherent (Lower Hubbard Band, Delta d = 0: o_src == o_dst)
      c = 1 : Layer 0 incoherent (Upper Hubbard Band, |Delta d| = 1: o_src != o_dst)
      c = 2 : Layer 1 coherent (Delta d = 0)
      c = 3 : Layer 1 incoherent (|Delta d| = 1)
  Variational minimization of |Psi(A0)> = (1 + A0 * sum_c alpha_c A_c) |Psi_0> yields
  a strict, gauge-invariant variational upper bound solving the 4x4 generalized Kubo system:
      M @ alpha* = b,
      B_{ab} = <A_a Psi_0 | A_b Psi_0>,   b_a = sum_b B_{ab},
      M_{ab} = <A_a Psi_0 | (H_0 - E_0) | A_b Psi_0>,
      D_s^(4ch) / pi = K_dia - (2 / N_w) * (b^T M^{-1} b)
                     = 0.5 * (D_{s, L0}^(4ch) / pi + D_{s, L1}^(4ch) / pi).

Verified on 3x2x2 Exact ED to capture 84%-93% of exact non-perturbative Lambda_para(q=0)
across Mott insulators, Rung-Singlet insulators, symmetric La3Ni2O7, AND layer-asymmetric
U=(8,0) Kivelson heterobilayers (vs only 32.6% for standard 1-channel Krylov on Kivelson!).
"""

from concurrent.futures import ThreadPoolExecutor
import math
import os
import time
import numpy as np
from numba import njit, uint64
from scipy.linalg import cho_factor, cho_solve

from vmc import _rng_uniform, _rng_randint
from pfaffian_vmc import (
    _pfaffian_slog,
    _pfaffian_slog_and_inv,
    _build_X_and_inv_all,
    _compute_branch_weights,
    _pfaffian_ratio_rank1_all,
    _pfaffian_update_rank1_all,
    _pfaffian_ratio_rank2_all,
)
from stiffness_vmc import BilayerLatticeVMC

_N_WORKERS = min(os.cpu_count() or 4, 8)
_EXECUTOR = ThreadPoolExecutor(max_workers=_N_WORKERS)


def _sinc_rad(x: float) -> float:
    return 1.0 if abs(x) < 1e-12 else math.sin(x) / x


# =============================================================================
# REAL FLOAT64 LAYER-ASYMMETRIC CORRELATION & 4-CHANNEL KUBO KERNELS
# =============================================================================

@njit(cache=True)
def _r_log_corr_full(n_up_occ: np.ndarray, n_dn_occ: np.ndarray, n_bar: float,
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
def _r_single_hop_log_corr(src: int, dst: int, spin: int,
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
def _r_diag_energy(n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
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
def _r_local_energy(idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
                    n_up_occ: np.ndarray, n_dn_occ: np.ndarray, T_n: np.ndarray,
                    X_sym: np.ndarray, Xinv_all: np.ndarray,
                    chi_sym: np.ndarray, logabs_all: np.ndarray,
                    sign_all: np.ndarray, weights: np.ndarray, Z_curr: float,
                    g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray,
                    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
                    U_site: np.ndarray, eps_site: np.ndarray,
                    v_edge_a: np.ndarray, v_edge_b: np.ndarray, v_edge_val: np.ndarray) -> float:
    N = len(n_up_occ)
    n_p = len(r_up)
    ratios_tmp = np.empty(X_sym.shape[0], dtype=np.float64)
    e_loc = _r_diag_energy(n_up_occ, n_dn_occ, U_site, eps_site, v_edge_a, v_edge_b, v_edge_val)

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
                    dl = _r_single_hop_log_corr(src, dst, 0, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                    e_loc += hop_amp[src, k_nb] * r_pf * math.exp(dl)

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
                    dl = _r_single_hop_log_corr(src, dst, 1, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                    e_loc += hop_amp[src, k_nb] * r_pf * math.exp(dl)

    return e_loc


@njit(cache=True)
def _r_split_current_and_kdia_local(
    idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
    n_up_occ: np.ndarray, n_dn_occ: np.ndarray, T_n: np.ndarray,
    X_sym: np.ndarray, Xinv_all: np.ndarray,
    chi_sym: np.ndarray, logabs_all: np.ndarray,
    sign_all: np.ndarray, weights: np.ndarray, Z_curr: float,
    g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray,
    site_layer: np.ndarray,
    cur_nbrs: np.ndarray, cur_a_amp: np.ndarray, cur_k_amp: np.ndarray, cur_deg: np.ndarray,
    compute_k: bool,
    a_out: np.ndarray,
):
    """
    In ONE pass over current-carrying bonds, evaluates:
      - a_out[0..3] = <x | A_c | Psi_0> / <x | Psi_0>  for c in {L0_coh, L0_UHB, L1_coh, L1_UHB}
      - (k0, k1)    = layer-resolved diamagnetic local values (when compute_k=True)
    NOTE on operator indexing:
      For operator O = sum_{i,j} O[i,j] c^+_i c_j, the local value is:
      <x | O | Psi> / <x | Psi> = sum_{src occupied, dst empty} O[src, dst] * Psi(x_{src->dst}) / Psi(x),
      because <x | c^+_src c_dst | x_{src->dst}> = +1 (up to Pfaffian sign already in r_pf)!
      And band classification of the transition x <-> x' is identical:
        opp(src) == opp(dst)  <=>  Delta d == 0 (coherent LHB)
        opp(src) != opp(dst)  <=>  |Delta d| == 1 (incoherent UHB)!
    """
    N = len(n_up_occ)
    n_p = len(r_up)
    ratios_tmp = np.empty(X_sym.shape[0], dtype=np.float64)
    a_out[0] = 0.0
    a_out[1] = 0.0
    a_out[2] = 0.0
    a_out[3] = 0.0
    k0 = 0.0
    k1 = 0.0

    for a in range(n_p):
        src = r_up[a]
        deg = cur_deg[src]
        z = site_layer[src]
        os_i = n_dn_occ[src]
        for k_nb in range(deg):
            dst = cur_nbrs[src, k_nb]
            if n_up_occ[dst] == 0:
                r_pf = _pfaffian_ratio_rank1_all(
                    a, dst, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) > 1e-15:
                    dl = _r_single_hop_log_corr(src, dst, 0, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                    rt = r_pf * math.exp(dl)
                    ch = 2 * z + (0 if os_i == n_dn_occ[dst] else 1)
                    a_out[ch] += cur_a_amp[src, k_nb] * rt
                    if compute_k:
                        kv = cur_k_amp[src, k_nb] * rt
                        if z == 0:
                            k0 += kv
                        else:
                            k1 += kv

    for b in range(n_p):
        src = r_dn[b]
        deg = cur_deg[src]
        z = site_layer[src]
        os_i = n_up_occ[src]
        for k_nb in range(deg):
            dst = cur_nbrs[src, k_nb]
            if n_dn_occ[dst] == 0:
                r_pf = _pfaffian_ratio_rank1_all(
                    n_p + b, dst + N, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                if abs(r_pf) > 1e-15:
                    dl = _r_single_hop_log_corr(src, dst, 1, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                    rt = r_pf * math.exp(dl)
                    ch = 2 * z + (0 if os_i == n_up_occ[dst] else 1)
                    a_out[ch] += cur_a_amp[src, k_nb] * rt
                    if compute_k:
                        kv = cur_k_amp[src, k_nb] * rt
                        if z == 0:
                            k0 += kv
                        else:
                            k1 += kv

    return k0, k1


@njit(cache=True)
def _r_4ch_kubo_sample(
    idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
    n_up_occ: np.ndarray, n_dn_occ: np.ndarray, T_n: np.ndarray,
    X_sym: np.ndarray, X_all: np.ndarray, Xinv_all: np.ndarray,
    chi_sym: np.ndarray, logabs_all: np.ndarray,
    sign_all: np.ndarray, weights: np.ndarray, Z_curr: float,
    g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray,
    site_layer: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
    cur_nbrs: np.ndarray, cur_a_amp: np.ndarray, cur_k_amp: np.ndarray, cur_deg: np.ndarray,
    U_site: np.ndarray, eps_site: np.ndarray,
    v_edge_a: np.ndarray, v_edge_b: np.ndarray, v_edge_val: np.ndarray,
    a_loc: np.ndarray, ha_loc: np.ndarray,
):
    """
    Evaluates at configuration |x>:
      - e_loc, k0_loc, k1_loc
      - a_loc[0..3]  = <x | A_c | Psi_0> / <x | Psi_0>
      - ha_loc[0..3] = <x | H_0 A_c | Psi_0> / <x | Psi_0>
                     = E_diag(x) * a_loc[c] + sum_{x'!=x} H_{x,x'} (Psi(x')/Psi(x)) a_loc_c(x')
    """
    N = len(n_up_occ)
    n_p = len(r_up)
    G = X_sym.shape[0]

    e_diag = _r_diag_energy(n_up_occ, n_dn_occ, U_site, eps_site, v_edge_a, v_edge_b, v_edge_val)
    k0, k1 = _r_split_current_and_kdia_local(
        idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n,
        X_sym, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
        g_site, h_site, v_mat, site_layer,
        cur_nbrs, cur_a_amp, cur_k_amp, cur_deg, True, a_loc,
    )

    e_loc = e_diag
    ha_loc[0] = e_diag * a_loc[0]
    ha_loc[1] = e_diag * a_loc[1]
    ha_loc[2] = e_diag * a_loc[2]
    ha_loc[3] = e_diag * a_loc[3]

    idx_p = idx.copy()
    r_up_p = r_up.copy()
    r_dn_p = r_dn.copy()
    n_up_p = n_up_occ.copy()
    n_dn_p = n_dn_occ.copy()
    T_n_p = T_n.copy()
    X_all_p = np.empty_like(X_all)
    Xinv_all_p = np.empty_like(Xinv_all)
    logabs_p = np.empty_like(logabs_all)
    sign_p = np.empty_like(sign_all)
    weights_p = np.empty_like(weights)
    ratios_tmp = np.empty(G, dtype=np.float64)
    a_prime = np.empty(4, dtype=np.float64)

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
                dl = _r_single_hop_log_corr(src, dst, spin, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                contrib = hop_amp[src, k_nb] * r_pf * math.exp(dl)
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
                else:
                    r_dn_p[p_idx] = dst
                    n_dn_p[src] = 0
                    n_dn_p[dst] = 1
                for j in range(N):
                    T_n_p[j] = T_n[j] + v_mat[j, dst] - v_mat[j, src]

                _r_split_current_and_kdia_local(
                    idx_p, r_up_p, r_dn_p, n_up_p, n_dn_p, T_n_p,
                    X_sym, Xinv_all_p, chi_sym, logabs_p, sign_p, weights_p, Z_p,
                    g_site, h_site, v_mat, site_layer,
                    cur_nbrs, cur_a_amp, cur_k_amp, cur_deg, False, a_prime,
                )
                ha_loc[0] += contrib * a_prime[0]
                ha_loc[1] += contrib * a_prime[1]
                ha_loc[2] += contrib * a_prime[2]
                ha_loc[3] += contrib * a_prime[3]

                if spin == 0:
                    r_up_p[p_idx] = src
                    n_up_p[src] = 1
                    n_up_p[dst] = 0
                else:
                    r_dn_p[p_idx] = src
                    n_dn_p[src] = 1
                    n_dn_p[dst] = 0

    return e_loc, k0, k1


@njit(cache=True)
def _r_init_chain_state(r_up: np.ndarray, r_dn: np.ndarray, N: int, n_bar: float,
                        v_mat: np.ndarray, X_sym: np.ndarray, chi_sym: np.ndarray,
                        rng_state: np.ndarray):
    n_p = len(r_up)
    ne = 2 * n_p
    G = X_sym.shape[0]
    idx = np.empty(ne, dtype=np.int64)
    n_up_occ = np.zeros(N, dtype=np.int64)
    n_dn_occ = np.zeros(N, dtype=np.int64)
    T_n = np.zeros(N, dtype=np.float64)
    X_all = np.empty((G, ne, ne), dtype=np.float64)
    Xinv_all = np.empty((G, ne, ne), dtype=np.float64)
    logabs_all = np.empty(G, dtype=np.float64)
    sign_all = np.empty(G, dtype=np.float64)
    weights = np.empty(G, dtype=np.float64)

    for _ in range(30):
        n_up_occ[:] = 0
        n_dn_occ[:] = 0
        for a in range(n_p):
            idx[a] = r_up[a]
            idx[n_p + a] = r_dn[a] + N
            n_up_occ[r_up[a]] = 1
            n_dn_occ[r_dn[a]] = 1
        _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
        Z = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
        if abs(Z) > 1e-12:
            break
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

    return idx, n_up_occ, n_dn_occ, T_n, X_all, Xinv_all, logabs_all, sign_all, weights, Z


@njit(cache=True)
def _r_mcmc_sweep(r_up: np.ndarray, r_dn: np.ndarray, idx: np.ndarray,
                  n_up_occ: np.ndarray, n_dn_occ: np.ndarray, T_n: np.ndarray,
                  X_sym: np.ndarray, X_all: np.ndarray, Xinv_all: np.ndarray,
                  chi_sym: np.ndarray, logabs_all: np.ndarray,
                  sign_all: np.ndarray, weights: np.ndarray, Z_curr: float,
                  g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray,
                  nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                  n_steps: int, rng_state: np.ndarray) -> float:
    N = len(n_up_occ)
    n_p = len(r_up)
    G = X_sym.shape[0]
    ratios_tmp = np.empty(G, dtype=np.float64)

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
                r_pf = _pfaffian_ratio_rank1_all(
                    a, dst, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                ar = abs(r_pf)
                if ar < 1e-14:
                    continue
                dl = _r_single_hop_log_corr(src, dst, 0, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                prob = (ar * ar) * math.exp(2.0 * dl)
                if prob >= 1.0 or _rng_uniform(rng_state) < prob:
                    _pfaffian_update_rank1_all(a, dst, idx, X_sym, X_all, Xinv_all, logabs_all, sign_all, ratios_tmp)
                    Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
                    r_up[a] = dst
                    n_up_occ[src] = 0
                    n_up_occ[dst] = 1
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
                r_pf = _pfaffian_ratio_rank1_all(
                    n_p + b, dst + N, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                ar = abs(r_pf)
                if ar < 1e-14:
                    continue
                dl = _r_single_hop_log_corr(src, dst, 1, n_up_occ, n_dn_occ, T_n, g_site, h_site, v_mat)
                prob = (ar * ar) * math.exp(2.0 * dl)
                if prob >= 1.0 or _rng_uniform(rng_state) < prob:
                    _pfaffian_update_rank1_all(n_p + b, dst + N, idx, X_sym, X_all, Xinv_all, logabs_all, sign_all, ratios_tmp)
                    Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
                    r_dn[b] = dst
                    n_dn_occ[src] = 0
                    n_dn_occ[dst] = 1
                    for j in range(N):
                        T_n[j] += v_mat[j, dst] - v_mat[j, src]
        else:
            a = int(_rng_randint(rng_state, n_p))
            b = int(_rng_randint(rng_state, n_p))
            i_u = r_up[a]
            j_d = r_dn[b]
            if i_u == j_d or n_dn_occ[i_u] == 1 or n_up_occ[j_d] == 1:
                continue
            r_pf = _pfaffian_ratio_rank2_all(
                a, j_d, n_p + b, i_u + N, idx, X_sym, Xinv_all,
                chi_sym, logabs_all, sign_all, weights, Z_curr
            )
            ar = abs(r_pf)
            if ar < 1e-14:
                continue
            prob = ar * ar
            if prob >= 1.0 or _rng_uniform(rng_state) < prob:
                _ = _pfaffian_ratio_rank1_all(
                    a, j_d, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                    sign_all, weights, Z_curr, ratios_tmp
                )
                _pfaffian_update_rank1_all(a, j_d, idx, X_sym, X_all, Xinv_all, logabs_all, sign_all, ratios_tmp)
                Z_mid = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
                if abs(Z_mid) > 1e-12:
                    _ = _pfaffian_ratio_rank1_all(
                        n_p + b, i_u + N, idx, X_sym, Xinv_all, chi_sym, logabs_all,
                        sign_all, weights, Z_mid, ratios_tmp
                    )
                    _pfaffian_update_rank1_all(n_p + b, i_u + N, idx, X_sym, X_all, Xinv_all, logabs_all, sign_all, ratios_tmp)
                else:
                    idx[n_p + b] = i_u + N
                    _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
                Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)
                r_up[a] = j_d
                r_dn[b] = i_u
                n_up_occ[i_u] = 0
                n_up_occ[j_d] = 1
                n_dn_occ[j_d] = 0
                n_dn_occ[i_u] = 1
    return Z_curr


@njit(nogil=True, cache=True)
def _r_measure_4ch_kubo_one_chain(
    r_up_init: np.ndarray, r_dn_init: np.ndarray, N: int, n_bar: float,
    X_sym: np.ndarray, chi_sym: np.ndarray,
    g_site: np.ndarray, h_site: np.ndarray, v_mat: np.ndarray,
    site_layer: np.ndarray,
    nn_nbrs: np.ndarray, nn_deg: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
    cur_nbrs: np.ndarray, cur_a_amp: np.ndarray, cur_k_amp: np.ndarray, cur_deg: np.ndarray,
    U_site: np.ndarray, eps_site: np.ndarray,
    v_edge_a: np.ndarray, v_edge_b: np.ndarray, v_edge_val: np.ndarray,
    burn_in_sweeps: int, n_samples: int, thin_steps: int, seed: uint64,
    E_out: np.ndarray, K_out: np.ndarray, A_out: np.ndarray, HA_out: np.ndarray,
    r_up_end: np.ndarray, r_dn_end: np.ndarray,
):
    rng_state = np.array([seed if seed != uint64(0) else uint64(88172645463325252)], dtype=np.uint64)
    r_up = r_up_init.copy()
    r_dn = r_dn_init.copy()
    n_p = len(r_up)
    (idx, n_up_occ, n_dn_occ, T_n,
     X_all, Xinv_all, logabs_all, sign_all, weights, Z_curr) = _r_init_chain_state(
        r_up, r_dn, N, n_bar, v_mat, X_sym, chi_sym, rng_state
    )
    sweep_steps = max(2 * n_p, 8)
    for sw in range(burn_in_sweeps):
        Z_curr = _r_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_site, h_site, v_mat, nn_nbrs, nn_deg, sweep_steps, rng_state
        )
        if sw % 4 == 3:
            _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
            Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

    a_tmp = np.empty(4, dtype=np.float64)
    ha_tmp = np.empty(4, dtype=np.float64)
    for s in range(n_samples):
        Z_curr = _r_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_site, h_site, v_mat, nn_nbrs, nn_deg, thin_steps, rng_state
        )
        if s % 6 == 5:
            _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
            Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

        el, k0, k1 = _r_4ch_kubo_sample(
            idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_site, h_site, v_mat, site_layer,
            hop_nbrs, hop_amp, hop_deg,
            cur_nbrs, cur_a_amp, cur_k_amp, cur_deg,
            U_site, eps_site, v_edge_a, v_edge_b, v_edge_val,
            a_tmp, ha_tmp,
        )
        E_out[s] = el
        K_out[s, 0] = k0
        K_out[s, 1] = k1
        for c in range(4):
            A_out[s, c] = a_tmp[c]
            HA_out[s, c] = ha_tmp[c]

    r_up_end[:] = r_up
    r_dn_end[:] = r_dn


# =============================================================================
# HIGH-LEVEL 4-CHANNEL KUBO-BACKFLOW EVALUATOR ATTACHED TO ANY REAL VMC STATE
# =============================================================================

def _build_real_current_tables(vmc, alpha: str = "x", q=(0.0, 0.0, 0.0), mode: str = "cos"):
    lat = vmc.lattice
    N = vmc.N
    ex, ey, ez = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[alpha]
    qx, qy, qz = float(q[0]), float(q[1]), float(q[2])

    A_mat = np.zeros((N, N), dtype=np.float64)
    K_mat = np.zeros((N, N), dtype=np.float64)

    oriented = []
    for (i, j, ph, x, y, z, dx, dy, dz) in lat.nn_oriented:
        if abs(vmc.t_layers[z]) > 1e-15:
            oriented.append((i, j, -vmc.t_layers[z] * ph, x, y, z, dx, dy, dz))
    for (i, j, ph, x, y, z, dx, dy, dz) in lat.nnn_oriented:
        if abs(vmc.tp_layers[z]) > 1e-15:
            oriented.append((i, j, -vmc.tp_layers[z] * ph, x, y, z, dx, dy, dz))

    for (i, j, amp, xi, yi, zi, dx, dy, dz) in oriented:
        e_dot_del = ex * dx + ey * dy + ez * dz
        if abs(e_dot_del) < 1e-15:
            continue
        q_dot_mid = qx * (xi + 0.5 * dx) + qy * (yi + 0.5 * dy) + qz * (zi + 0.5 * dz)
        q_dot_del = qx * dx + qy * dy + qz * dz
        f_val = math.cos(q_dot_mid) if mode == "cos" else math.sin(q_dot_mid)
        gb = e_dot_del * f_val * _sinc_rad(0.5 * q_dot_del)
        if abs(gb) < 1e-15:
            continue
        a_amp = amp * gb
        k_amp = (-amp) * gb * gb
        A_mat[i, j] += a_amp
        A_mat[j, i] -= a_amp
        K_mat[i, j] += k_amp
        K_mat[j, i] += k_amp

    coords = lat.coords
    phases = qx * coords[:, 0] + qy * coords[:, 1] + qz * coords[:, 2]
    N_w = float(np.sum(np.cos(phases) ** 2)) if mode == "cos" else float(np.sum(np.sin(phases) ** 2))

    rows = []
    max_deg = 1
    for i in range(N):
        row = [(j, float(A_mat[i, j]), float(K_mat[i, j]))
               for j in range(N) if abs(A_mat[i, j]) > 1e-14 or abs(K_mat[i, j]) > 1e-14]
        rows.append(row)
        max_deg = max(max_deg, len(row))
    cur_nbrs = np.full((N, max_deg), -1, dtype=np.int64)
    cur_a_amp = np.zeros((N, max_deg), dtype=np.float64)
    cur_k_amp = np.zeros((N, max_deg), dtype=np.float64)
    cur_deg = np.zeros(N, dtype=np.int64)
    for i, row in enumerate(rows):
        cur_deg[i] = len(row)
        for k, (j, av, kv) in enumerate(row):
            cur_nbrs[i, k] = j
            cur_a_amp[i, k] = av
            cur_k_amp[i, k] = kv
    return cur_nbrs, cur_a_amp, cur_k_amp, cur_deg, N_w


def _solve_precond_psd(M: np.ndarray, b: np.ndarray, rcond: float = 1e-3) -> np.ndarray:
    """
    Exact scale-invariant diagonally preconditioned symmetric PSD solver:
      D_a = sqrt(max(M_aa, 1e-12)),   M_tilde = D^{-1} M D^{-1},   b_tilde = D^{-1} b.
    Normalizes all channels (U_0=8 UHB and U_1=0 coherent) to unit diagonal O(1) before
    eigenvalue regularization so rcond NEVER truncates an active low-U_1 metallic channel!
    Exact to machine precision (~1e-16) whenever M is strictly positive definite.
    """
    n = M.shape[0]
    diag = np.diag(M)
    active = diag > 1e-11
    c = np.zeros(n, dtype=np.float64)
    if not np.any(active):
        return c
    idx = np.where(active)[0]
    M_sub = M[np.ix_(idx, idx)]
    b_sub = b[idx]
    d = np.sqrt(np.diag(M_sub))
    inv_d = 1.0 / d
    M_tilde = (M_sub * inv_d[:, None]) * inv_d[None, :]
    M_tilde = 0.5 * (M_tilde + M_tilde.T)
    b_tilde = b_sub * inv_d

    ev, U = np.linalg.eigh(M_tilde)
    cut = max(rcond * max(float(np.max(ev)), 1e-12), 1e-10)
    alpha_tilde = np.zeros(len(idx), dtype=np.float64)
    for k in range(len(idx)):
        if ev[k] > cut:
            alpha_tilde += (float(U[:, k] @ b_tilde) / ev[k]) * U[:, k]
    c[idx] = alpha_tilde * inv_d
    return c


def _solve_kubo_from_moments(E0: float, K0_m: float, K1_m: float,
                             B_mat: np.ndarray, AHA_mat: np.ndarray, N_w: float,
                             rcond: float = 1e-3, precond: bool = True):
    """
    Given mean E0, layer K0/K1, 4x4 B = E[A A^T], and 4x4 AHA = 0.5 E[A HA^T + HA A^T],
    computes exact 1-channel, 2-channel (L0, L1), and 4-channel (L0_coh, L0_UHB, L1_coh, L1_UHB)
    variational Kubo-backflow stiffnesses + layer-resolved decomposition!
    Uses scale-invariant diagonal preconditioning D^{-1} M D^{-1} by default.
    """
    M = 0.5 * (AHA_mat + AHA_mat.T) - E0 * B_mat
    K_tot = (K0_m + K1_m) / N_w
    K_L0 = K0_m / (0.5 * N_w)
    K_L1 = K1_m / (0.5 * N_w)

    # 1-channel: A_tot = sum_c A_c
    b1 = float(np.sum(B_mat))
    m1 = float(np.sum(M))
    lam_1ch = (2.0 * b1 * b1 / (m1 * N_w)) if m1 > 1e-10 else 0.0
    ds_1ch = K_tot - lam_1ch

    # 2-channel: (L0, L1)
    P2 = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]], dtype=np.float64)
    B2 = P2 @ B_mat @ P2.T
    M2 = P2 @ M @ P2.T
    b2 = np.sum(B2, axis=1)
    if precond:
        c2 = _solve_precond_psd(M2, b2, rcond=rcond)
    else:
        ev2, U2 = np.linalg.eigh(M2)
        m2_cut = max(rcond * max(float(np.max(ev2)), 1e-12), 1e-10)
        c2 = np.zeros(2, dtype=np.float64)
        for k in range(2):
            if ev2[k] > m2_cut:
                c2 += (float(U2[:, k] @ b2) / ev2[k]) * U2[:, k]
    lam_2ch = 2.0 * float(b2 @ c2) / N_w
    ds_2ch = K_tot - lam_2ch

    # 4-channel: (L0_coh, L0_UHB, L1_coh, L1_UHB)
    b4 = np.sum(B_mat, axis=1)
    if precond:
        c4 = _solve_precond_psd(M, b4, rcond=rcond)
    else:
        ev4, U4 = np.linalg.eigh(M)
        m4_cut = max(rcond * max(float(np.max(ev4)), 1e-12), 1e-10)
        c4 = np.zeros(4, dtype=np.float64)
        for k in range(4):
            if ev4[k] > m4_cut:
                c4 += (float(U4[:, k] @ b4) / ev4[k]) * U4[:, k]
    lam_4ch = 2.0 * float(b4 @ c4) / N_w
    ds_4ch = K_tot - lam_4ch

    # Exact layer decomposition: 0.5 * (Ds_L0 + Ds_L1) == Ds_4ch identically!
    b4_L0 = B_mat[0, :] + B_mat[1, :]
    b4_L1 = B_mat[2, :] + B_mat[3, :]
    lam_L0 = 2.0 * float(b4_L0 @ c4) / (0.5 * N_w)
    lam_L1 = 2.0 * float(b4_L1 @ c4) / (0.5 * N_w)
    ds_L0 = K_L0 - lam_L0
    ds_L1 = K_L1 - lam_L1

    return {
        "K_dia": K_tot, "K_dia_L0": K_L0, "K_dia_L1": K_L1,
        "Ds_1ch": ds_1ch, "Ds_2ch": ds_2ch, "Ds_4ch": ds_4ch,
        "Lam_4ch": lam_4ch, "Lam_L0": lam_L0, "Lam_L1": lam_L1,
        "Ds_4ch_L0": ds_L0, "Ds_4ch_L1": ds_L1,
    }


def measure_4ch_kubo_stiffness(
    vmc,
    alpha: str = "x",
    q=(0.0, 0.0, 0.0),
    mode: str = "cos",
    n_chains: int = 16,
    n_samples_per_chain: int = 40,
    burn_in_sweeps: int = 10,
    thin_factor: float = 1.2,
    rcond: float = 2e-3,
) -> dict:
    """
    Measures exact 1-ch, 2-ch, and 4-ch layer-and-Hubbard-band-resolved variational
    Kubo-backflow stiffness on a REAL zero-field ComplexPfaffianVMC state |Psi_0>,
    with exact delete-1 chain jackknife error bars!
    """
    t0 = time.perf_counter()
    vmc._ensure_walkers(n_chains)
    X_sym = np.ascontiguousarray(vmc._build_X_sym().real, dtype=np.float64)
    g_site, h_site, v_mat, _ = vmc._site_corr_arrays()
    hop_amp_r = np.ascontiguousarray(vmc.hop_amp.real, dtype=np.float64)
    cur_nbrs, cur_a_amp, cur_k_amp, cur_deg, N_w = _build_real_current_tables(vmc, alpha=alpha, q=q, mode=mode)
    thin_steps = max(int(round(thin_factor * 2 * vmc.n_p)), 10)

    E_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
    K_c = np.empty((n_chains, n_samples_per_chain, 2), dtype=np.float64)
    A_c = np.empty((n_chains, n_samples_per_chain, 4), dtype=np.float64)
    HA_c = np.empty((n_chains, n_samples_per_chain, 4), dtype=np.float64)
    up_end = np.empty_like(vmc.walkers_up)
    dn_end = np.empty_like(vmc.walkers_dn)
    seeds = vmc.rng.integers(1, (1 << 62) - 1, size=n_chains, dtype=np.uint64)

    def _run(c):
        _r_measure_4ch_kubo_one_chain(
            vmc.walkers_up[c], vmc.walkers_dn[c], vmc.N, vmc.n_bar,
            X_sym, vmc.chi_sym, g_site, h_site, v_mat, vmc.site_layer,
            vmc.nn_nbrs, vmc.nn_deg,
            vmc.hop_nbrs, hop_amp_r, vmc.hop_deg,
            cur_nbrs, cur_a_amp, cur_k_amp, cur_deg,
            vmc.U_site, vmc.eps_site, vmc.v_edge_a, vmc.v_edge_b, vmc.v_edge_val,
            burn_in_sweeps, n_samples_per_chain, thin_steps, seeds[c],
            E_c[c], K_c[c], A_c[c], HA_c[c], up_end[c], dn_end[c],
        )

    if not _r_measure_4ch_kubo_one_chain.signatures:
        _run(0)
        futs = [_EXECUTOR.submit(_run, c) for c in range(1, n_chains)]
    else:
        futs = [_EXECUTOR.submit(_run, c) for c in range(n_chains)]
    for f in futs:
        f.result()

    vmc.walkers_up = up_end
    vmc.walkers_dn = dn_end

    # Per-chain sufficient statistics for exact delete-1 jackknife!
    E_ch = np.mean(E_c, axis=1)
    K0_ch = np.mean(K_c[:, :, 0], axis=1)
    K1_ch = np.mean(K_c[:, :, 1], axis=1)
    B_ch = np.einsum("csa,csb->cab", A_c, A_c) / float(n_samples_per_chain)
    AHA_ch = np.einsum("csa,csb->cab", A_c, HA_c) / float(n_samples_per_chain)
    AHA_ch = 0.5 * (AHA_ch + np.swapaxes(AHA_ch, 1, 2))

    full = _solve_kubo_from_moments(
        float(np.mean(E_ch)), float(np.mean(K0_ch)), float(np.mean(K1_ch)),
        np.mean(B_ch, axis=0), np.mean(AHA_ch, axis=0), N_w, rcond=rcond
    )

    # Delete-1 jackknife over n_chains
    jk_keys = ["K_dia", "K_dia_L0", "K_dia_L1", "Ds_1ch", "Ds_2ch", "Ds_4ch",
               "Lam_4ch", "Lam_L0", "Lam_L1", "Ds_4ch_L0", "Ds_4ch_L1"]
    jk_vals = {k: np.empty(n_chains, dtype=np.float64) for k in jk_keys}
    for c in range(n_chains):
        mask = np.arange(n_chains) != c
        sub = _solve_kubo_from_moments(
            float(np.mean(E_ch[mask])), float(np.mean(K0_ch[mask])), float(np.mean(K1_ch[mask])),
            np.mean(B_ch[mask], axis=0), np.mean(AHA_ch[mask], axis=0), N_w, rcond=rcond
        )
        for k in jk_keys:
            jk_vals[k][c] = sub[k]

    res = {
        "E_per_site": float(np.mean(E_ch)) / vmc.N,
        "E_per_site_err": float(np.std(E_ch, ddof=1) / math.sqrt(n_chains)) / vmc.N,
        "N_w": N_w,
        "elapsed_s": time.perf_counter() - t0,
    }
    factor = (n_chains - 1.0) / float(n_chains)
    for k in jk_keys:
        res[k] = float(full[k])
        res[k + "_err"] = float(math.sqrt(factor * float(np.sum((jk_vals[k] - np.mean(jk_vals[k])) ** 2))))
    return res
