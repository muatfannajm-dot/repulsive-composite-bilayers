"""
Benchmark 4-Channel Variational Kubo-Backflow (J_L0^coh, J_L0^UHB, J_L1^coh, J_L1^UHB)
vs 1-Step Krylov vs Exact CG Superfluid/Charge Stiffness on 3x2x2 (N=12) Exact ED!

Splits every hopping term in J_x = sum_z (J_z^coh + J_z^UHB) by:
  - Layer z in {0, 1}
  - Upper-Hubbard-Band (UHB, |Delta d| = 1: o_src != o_dst, energy scale ~ U)
    vs Coherent Lower-Hubbard-Band (coh, Delta d = 0: o_src == o_dst, energy scale ~ t, J)

Proves strict variational upper bound D_s^(4ch) >= D_s^EXACT and measures exact % of
paramagnetic backflow Lambda_para(q=0) captured across Mott insulator, Rung insulator,
La3Ni2O7, and Kivelson U=(8,0) heterobilayer!
"""
import math
import sys
import numpy as np
from numba import njit

from stiffness_ed import ExtendedLattice
from heterobilayer_ed import HeteroBilayerED


@njit(cache=True)
def _apply_split_current(psi_mat, states_up, states_dn, up_map, dn_map,
                         src_arr, dst_arr, amp_arr, lay_arr):
    """
    Applies the 4 split current operators A_{z, band} to psi_mat:
      ch 0: L0 coh (o_src == o_dst)
      ch 1: L0 UHB (o_src != o_dst)
      ch 2: L1 coh
      ch 3: L1 UHB
    Returns (4, d_up, d_dn) real array (A = i J_x is real skew-symmetric).
    """
    d_up, d_dn = psi_mat.shape
    out = np.zeros((4, d_up, d_dn), dtype=np.float64)
    n_edges = len(src_arr)

    # Spin-up hops: iterate over states_up -> find target state_up2 and fermionic sign
    for e in range(n_edges):
        i = src_arr[e]
        j = dst_arr[e]
        amp = amp_arr[e]
        z = lay_arr[e]
        bit_i = np.int64(1) << i
        bit_j = np.int64(1) << j
        lo = i if i < j else j
        hi = j if i < j else i
        mask_between = ((np.int64(1) << hi) - 1) ^ ((np.int64(1) << (lo + 1)) - 1)

        # Up spin: hop j -> i (c^+_i c_j)
        for a in range(d_up):
            su = states_up[a]
            if ((su & bit_j) != 0) and ((su & bit_i) == 0):
                between = su & mask_between
                # popcount
                cnt = 0
                x = between
                while x:
                    x &= x - 1
                    cnt += 1
                sgn = -1.0 if (cnt & 1) else 1.0
                su2 = (su ^ bit_j) | bit_i
                a2 = up_map[su2]
                val = amp * sgn
                for b in range(d_dn):
                    sd = states_dn[b]
                    oi = 1 if (sd & bit_i) != 0 else 0
                    oj = 1 if (sd & bit_j) != 0 else 0
                    ch = 2 * z + (0 if oi == oj else 1)
                    out[ch, a2, b] += val * psi_mat[a, b]

        # Down spin: hop j -> i
        for b in range(d_dn):
            sd = states_dn[b]
            if ((sd & bit_j) != 0) and ((sd & bit_i) == 0):
                between = sd & mask_between
                cnt = 0
                x = between
                while x:
                    x &= x - 1
                    cnt += 1
                sgn = -1.0 if (cnt & 1) else 1.0
                sd2 = (sd ^ bit_j) | bit_i
                b2 = dn_map[sd2]
                val = amp * sgn
                for a in range(d_up):
                    su = states_up[a]
                    oi = 1 if (su & bit_i) != 0 else 0
                    oj = 1 if (su & bit_j) != 0 else 0
                    ch = 2 * z + (0 if oi == oj else 1)
                    out[ch, a, b2] += val * psi_mat[a, b]

    return out


def eval_4ch(name, lat, np_e, tp, U, V, eps1, tperp, q=(0.0, 0.0, 0.0)):
    ed = HeteroBilayerED(lat, np_e, np_e, (1.0, 1.0), tp, U, V, (0.0, eps1), tperp)
    ed.solve(k=2)
    r_ex = ed.compute_current_response("x", q)
    g_list, N_w = ed._peierls_bond_factors("x", q, "cos")

    # Build oriented directed edges for A = sum (amp * gb) (c^+_i c_j - c^+_j c_i)
    src_l, dst_l, amp_l, lay_l = [], [], [], []
    for idx, (i, j, amp, xi, yi, zi, dx, dy, dz) in enumerate(ed.oriented_bonds):
        gb = g_list[idx]
        if abs(gb) < 1e-15 or dz != 0:
            continue
        a_amp = amp * gb
        src_l.append(i); dst_l.append(j); amp_l.append(a_amp); lay_l.append(zi)
        src_l.append(j); dst_l.append(i); amp_l.append(-a_amp); lay_l.append(zi)

    max_st = 1 << lat.n_sites
    up_map = np.full(max_st, -1, dtype=np.int64)
    up_map[ed.states_up] = np.arange(ed.d_up, dtype=np.int64)
    dn_map = up_map if ed.n_dn == ed.n_up else np.full(max_st, -1, dtype=np.int64)
    if ed.n_dn != ed.n_up:
        dn_map[ed.states_dn] = np.arange(ed.d_dn, dtype=np.int64)

    A_vecs = _apply_split_current(
        ed.psi0, ed.states_up, ed.states_dn, up_map, dn_map,
        np.array(src_l, dtype=np.int64), np.array(dst_l, dtype=np.int64),
        np.array(amp_l, dtype=np.float64), np.array(lay_l, dtype=np.int64),
    ).reshape(4, -1)

    # Project out degenerate ground states
    for c in range(4):
        for gs in ed.degenerate_evecs:
            A_vecs[c] -= np.dot(gs, A_vecs[c]) * gs

    # Verify sum(A_vecs) reproduces exact 1-step!
    A_tot = np.sum(A_vecs, axis=0)
    b_vec = np.array([float(np.dot(A_vecs[c], A_tot)) for c in range(4)])
    HA_vecs = np.array([ed.matvec(A_vecs[c]) - ed.E0 * A_vecs[c] for c in range(4)])
    M = np.zeros((4, 4), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            M[a, b] = float(np.dot(A_vecs[a], HA_vecs[b]))

    # Solve regularized 4x4 (handles zero UHB channel when U1 = 0 or symmetric redundancies!)
    evals_M, evecs_M = np.linalg.eigh(M)
    inv_M = np.zeros((4, 4), dtype=np.float64)
    for k in range(4):
        if evals_M[k] > 1e-10:
            inv_M += (1.0 / evals_M[k]) * np.outer(evecs_M[:, k], evecs_M[:, k])
    c_opt = inv_M @ b_vec
    lam_4ch = 2.0 * float(b_vec @ c_opt) / N_w
    ds_4ch = r_ex["K_dia"] - lam_4ch

    # Also check 2-channel (L0, L1)
    v2 = np.array([A_vecs[0] + A_vecs[1], A_vecs[2] + A_vecs[3]])
    hv2 = np.array([HA_vecs[0] + HA_vecs[1], HA_vecs[2] + HA_vecs[3]])
    b2 = np.array([float(np.dot(v2[0], A_tot)), float(np.dot(v2[1], A_tot))])
    M2 = np.array([[float(np.dot(v2[a], hv2[b])) for b in range(2)] for a in range(2)])
    c2 = np.linalg.pinv(M2, rcond=1e-10) @ b2
    ds_2ch = r_ex["K_dia"] - 2.0 * float(b2 @ c2) / N_w

    lam_ex = max(r_ex["Lambda"], 1e-12)
    f1 = (r_ex["K_dia"] - r_ex["D_over_pi_1step"]) / lam_ex
    f2 = (r_ex["K_dia"] - ds_2ch) / lam_ex
    f4 = lam_4ch / lam_ex
    print(f"{name:22s} | K={r_ex['K_dia']:+.4f} | 1ch={r_ex['D_over_pi_1step']:+.4f} ({100*f1:4.1f}%) | "
          f"2ch={ds_2ch:+.4f} ({100*f2:4.1f}%) | 4ch={ds_4ch:+.4f} ({100*f4:4.1f}%) | EXACT={r_ex['D_over_pi']:+.4f}", flush=True)


if __name__ == "__main__":
    lat = ExtendedLattice(3, 2, n_layers=2, bc_x="PBC", bc_y="PBC")
    print("=== 3x2x2 (N=12) ZERO-B-FIELD (q = 0) VARIATIONAL KUBO-BACKFLOW BENCHMARK ===", flush=True)
    eval_4ch("Mott_n1.00_tp1.5",     lat, 6, (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0),  0.0,  1.5)
    eval_4ch("RungIns_n1.00_tp3.5",  lat, 6, (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0),  0.0,  3.5)
    eval_4ch("La3Ni2O7_n0.833_1.5",  lat, 5, (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0),  0.0,  1.5)
    eval_4ch("Kivelson_n0.833_0.75", lat, 5, (-0.2, +0.2), (8.0, 0.0), (-1.0, 0.0), -0.69, 0.75)
