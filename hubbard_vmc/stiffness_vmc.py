"""
Phase 3 Step 4: Extended SU(2) Spin-Singlet Pfaffian mVMC Engine for:
  1. Single-Layer Extended t-t'-U-V Hubbard Model (e.g., 4x8 PBC at n=0.875)
  2. Bilayer t-t'-t_perp-U-V-V_perp Hubbard Model (e.g., 4x4x2 = 32 sites, La3Ni2O7-inspired)
  3. Exact 1-Step Variational Superfluid Stiffness D_s^(1)/pi & Kohn Drude Weight D^(1)/pi
     directly on 32-site SU(2) Pfaffian wavefunctions, plus exact diamagnetic weight K_dia
     and APBC-PBC macroscopic flux-twist rigidity.

Reuses all low-level Parlett-Reid, rank-1/rank-2, and correlation kernels from
pfaffian_vmc.py and vmc.py without modifying any verified Phase 1/2 files.
"""

import math
import time
import numpy as np
from numba import njit, uint64
from scipy.linalg import cho_factor, cho_solve

from vmc import (
    _EXECUTOR,
    _compute_log_corr_full,
    _single_hop_log_corr_ratio,
    _compute_branch_weights,
)
from pfaffian_vmc import (
    PfaffianHubbardVMC,
    _build_X_and_inv_all,
    _pfaffian_ratio_rank1_all,
    _pfaffian_update_rank1_all,
    _pf_init_chain_state,
    _pf_mcmc_sweep,
    _pf_compute_O_row,
    _pf_offdiag_spin_exchange,
    _pf_bond_pairing_matrix,
)
from stiffness_ed import _sinc_rad


# =============================================================================
# BILAYER LATTICE FOR VMC (4x4x2 = 32 SITES, FULLY COMPATIBLE WITH PFAFFIAN VMC)
# =============================================================================

class BilayerLatticeVMC:
    """
    2D Bilayer lattice Lx x Ly x 2 for SU(2) Pfaffian mVMC.
    Site index: i = z * (lx * ly) + y * lx + x, z in {0, 1}.
    Compatible with PfaffianHubbardVMC plus interlayer t_perp, rung bonds,
    layer-resolved Jastrow classes, and bilayer symmetries.
    """

    def __init__(self, lx: int, ly: int, bc_x: str = "PBC", bc_y: str = "PBC"):
        self.lx = int(lx)
        self.ly = int(ly)
        self.n_layers = 2
        self.n_plane = self.lx * self.ly
        self.n_sites = 2 * self.n_plane
        self.bc_x = bc_x.upper()
        self.bc_y = bc_y.upper()

        self.coords = np.zeros((self.n_sites, 3), dtype=np.int64)
        for z in range(2):
            for y in range(self.ly):
                for x in range(self.lx):
                    i = self.site(x, y, z)
                    self.coords[i] = (x, y, z)

        self._build_bonds()
        self._build_neighbor_arrays()
        self._build_displacement_table()
        self._build_pairing_bonds()

    def site(self, x: int, y: int, z: int) -> int:
        return z * self.n_plane + y * self.lx + x

    def _step(self, x: int, y: int, z: int, dx: int, dy: int):
        nx = x + dx
        ny = y + dy
        phase = 1.0
        if nx < 0 or nx >= self.lx:
            if self.bc_x == "OBC":
                return -1, 0.0
            if self.bc_x == "APBC":
                phase *= -1.0
            nx %= self.lx
        if ny < 0 or ny >= self.ly:
            if self.bc_y == "OBC":
                return -1, 0.0
            if self.bc_y == "APBC":
                phase *= -1.0
            ny %= self.ly
        return self.site(nx, ny, z), phase

    def _build_bonds(self):
        self.nn_oriented = []
        self.nnn_oriented = []
        self.rung_oriented = []

        for z in range(2):
            for y in range(self.ly):
                for x in range(self.lx):
                    i = self.site(x, y, z)
                    for dx, dy in [(1, 0), (0, 1)]:
                        j, ph = self._step(x, y, z, dx, dy)
                        if j >= 0 and j != i:
                            self.nn_oriented.append((i, j, ph, x, y, z, dx, dy, 0))
                    for dx, dy in [(1, 1), (1, -1)]:
                        j, ph = self._step(x, y, z, dx, dy)
                        if j >= 0 and j != i:
                            self.nnn_oriented.append((i, j, ph, x, y, z, dx, dy, 0))

        for y in range(self.ly):
            for x in range(self.lx):
                i0 = self.site(x, y, 0)
                i1 = self.site(x, y, 1)
                self.rung_oriented.append((i0, i1, 1.0, x, y, 0, 0, 0, 1))

        nn_map = {}
        for (i, j, ph, *_r) in self.nn_oriented:
            a, b = (i, j) if i < j else (j, i)
            nn_map[(a, b)] = nn_map.get((a, b), 0.0) + ph
        self.nn_bonds = [(a, b, ph) for (a, b), ph in sorted(nn_map.items()) if abs(ph) > 1e-12]

        nnn_map = {}
        for (i, j, ph, *_r) in self.nnn_oriented:
            a, b = (i, j) if i < j else (j, i)
            nnn_map[(a, b)] = nnn_map.get((a, b), 0.0) + ph
        self.nnn_bonds = [(a, b, ph) for (a, b), ph in sorted(nnn_map.items()) if abs(ph) > 1e-12]

        self.rung_bonds = [(i0, i1, 1.0) for (i0, i1, *_r) in self.rung_oriented]

    def _build_neighbor_arrays(self):
        # Include both intralayer NN and interlayer rung in nn_nbrs (for DH & local MCMC moves!)
        nn_sets = [set() for _ in range(self.n_sites)]
        for a, b, _ in self.nn_bonds:
            nn_sets[a].add(b)
            nn_sets[b].add(a)
        for a, b, _ in self.rung_bonds:
            nn_sets[a].add(b)
            nn_sets[b].add(a)
        max_nn = max((len(s) for s in nn_sets), default=1)
        self.nn_nbrs = np.full((self.n_sites, max_nn), -1, dtype=np.int64)
        self.nn_deg = np.zeros(self.n_sites, dtype=np.int64)
        for i in range(self.n_sites):
            nbrs = sorted(nn_sets[i])
            self.nn_deg[i] = len(nbrs)
            for k, nb in enumerate(nbrs):
                self.nn_nbrs[i, k] = nb

        nnn_sets = [set() for _ in range(self.n_sites)]
        for a, b, _ in self.nnn_bonds:
            nnn_sets[a].add(b)
            nnn_sets[b].add(a)
        max_nnn = max((len(s) for s in nnn_sets), default=1)
        self.nnn_nbrs = np.full((self.n_sites, max_nnn), -1, dtype=np.int64)
        self.nnn_deg = np.zeros(self.n_sites, dtype=np.int64)
        for i in range(self.n_sites):
            nbrs = sorted(nnn_sets[i])
            self.nnn_deg[i] = len(nbrs)
            for k, nb in enumerate(nbrs):
                self.nnn_nbrs[i, k] = nb

    def build_hopping_matrix(self, t: float = 1.0, tp: float = 0.0, t_perp: float = 0.0) -> np.ndarray:
        T = np.zeros((self.n_sites, self.n_sites), dtype=np.float64)
        for a, b, ph in self.nn_bonds:
            T[a, b] -= t * ph
            T[b, a] -= t * ph
        if abs(tp) > 0.0:
            for a, b, ph in self.nnn_bonds:
                T[a, b] -= tp * ph
                T[b, a] -= tp * ph
        if abs(t_perp) > 0.0:
            for a, b, ph in self.rung_bonds:
                T[a, b] -= t_perp * ph
                T[b, a] -= t_perp * ph
        return T

    def hopping_csr_arrays(self, t: float = 1.0, tp: float = 0.0, t_perp: float = 0.0):
        T = self.build_hopping_matrix(t=t, tp=tp, t_perp=t_perp)
        rows = []
        max_deg = 0
        for i in range(self.n_sites):
            row = [(j, T[i, j]) for j in range(self.n_sites) if abs(T[i, j]) > 1e-14]
            rows.append(row)
            max_deg = max(max_deg, len(row))
        max_deg = max(max_deg, 1)
        hop_nbrs = np.full((self.n_sites, max_deg), -1, dtype=np.int64)
        hop_amp = np.zeros((self.n_sites, max_deg), dtype=np.float64)
        hop_deg = np.zeros(self.n_sites, dtype=np.int64)
        for i, row in enumerate(rows):
            hop_deg[i] = len(row)
            for k, (j, amp) in enumerate(row):
                hop_nbrs[i, k] = j
                hop_amp[i, k] = amp
        return hop_nbrs, hop_amp, hop_deg

    def _build_displacement_table(self):
        class_map = {}
        self.jastrow_class = np.zeros((self.n_sites, self.n_sites), dtype=np.int64)
        self.dist_sq = np.zeros((self.n_sites, self.n_sites), dtype=np.float64)
        for i in range(self.n_sites):
            xi, yi, zi = int(self.coords[i, 0]), int(self.coords[i, 1]), int(self.coords[i, 2])
            for j in range(self.n_sites):
                xj, yj, zj = int(self.coords[j, 0]), int(self.coords[j, 1]), int(self.coords[j, 2])
                adx = min(abs(xj - xi), self.lx - abs(xj - xi)) if self.bc_x != "OBC" else abs(xj - xi)
                ady = min(abs(yj - yi), self.ly - abs(yj - yi)) if self.bc_y != "OBC" else abs(yj - yi)
                adz = abs(zj - zi)
                self.dist_sq[i, j] = float(adx * adx + ady * ady)
                if i == j:
                    self.jastrow_class[i, j] = -1
                else:
                    if self.lx == self.ly and self.bc_x == self.bc_y:
                        key = (min(adx, ady), max(adx, ady), adz)
                    else:
                        key = (adx, ady, adz)
                    if key not in class_map:
                        class_map[key] = len(class_map)
                    self.jastrow_class[i, j] = class_map[key]
        self.n_jastrow_classes = len(class_map)

    def _build_pairing_bonds(self):
        self.x_bonds = []
        self.y_bonds = []
        self.site_dwave = []
        for i in range(self.n_sites):
            x, y, z = int(self.coords[i, 0]), int(self.coords[i, 1]), int(self.coords[i, 2])
            jx, phx = self._step(x, y, z, 1, 0)
            if jx >= 0 and jx != i:
                self.x_bonds.append((i, jx, phx))
            jy, phy = self._step(x, y, z, 0, 1)
            if jy >= 0 and jy != i:
                self.y_bonds.append((i, jy, phy))
            d_list = []
            for dx, dy, sgn in [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0)]:
                nb, ph = self._step(x, y, z, dx, dy)
                if nb >= 0 and nb != i:
                    d_list.append((nb, sgn * ph))
            self.site_dwave.append(d_list)

    def momentum_grid(self):
        qx = np.array([2.0 * math.pi * m / self.lx for m in range(self.lx)], dtype=np.float64)
        qy = np.array([2.0 * math.pi * m / self.ly for m in range(self.ly)], dtype=np.float64)
        return qx, qy

    def build_oriented_hop_bonds(self, t: float = 1.0, tp: float = 0.0, t_perp: float = 0.0):
        bonds = []
        if abs(t) > 0.0:
            for (i, j, ph, x, y, z, dx, dy, dz) in self.nn_oriented:
                bonds.append((i, j, -t * ph, x, y, z, dx, dy, dz))
        if abs(tp) > 0.0:
            for (i, j, ph, x, y, z, dx, dy, dz) in self.nnn_oriented:
                bonds.append((i, j, -tp * ph, x, y, z, dx, dy, dz))
        if abs(t_perp) > 0.0:
            for (i, j, ph, x, y, z, dx, dy, dz) in self.rung_oriented:
                bonds.append((i, j, -t_perp * ph, x, y, z, dx, dy, dz))
        return bonds


def make_bilayer_2sub_tying(lat: BilayerLatticeVMC):
    """
    2-sublattice (checkerboard AFM + interlayer rung singlet + d-wave + s+-)
    parameter tying for a bilayer Lx x Ly x 2 PBC lattice.
    Symmetries enforced on F_{ij}:
      - Even sublattice translations (dx + dy even) within each layer
      - Layer exchange (z -> 1 - z)
      - Simultaneous checkerboard shift (x+1, y) combined with spin flip F -> F^T
        (so AFM staggered magnetization + rung singlets + d-wave + s+- are ALL allowed!).
    For 4x4x2 (N=32), reduces 1024 F parameters down to ~64 clean physical parameters!
    """
    N = lat.n_sites
    lx, ly = lat.lx, lat.ly
    perms = []
    # 1. All translations with (dx + dy) even (preserves checkerboard sublattice)
    for dx in range(lx):
        for dy in range(ly):
            if (dx + dy) % 2 == 0:
                p = np.empty(N, dtype=np.int64)
                for i in range(N):
                    x, y, z = int(lat.coords[i, 0]), int(lat.coords[i, 1]), int(lat.coords[i, 2])
                    p[i] = lat.site((x + dx) % lx, (y + dy) % ly, z)
                perms.append((p, False))
    # 2. Layer swap z -> 1 - z
    p_lz = np.empty(N, dtype=np.int64)
    for i in range(N):
        x, y, z = int(lat.coords[i, 0]), int(lat.coords[i, 1]), int(lat.coords[i, 2])
        p_lz[i] = lat.site(x, y, 1 - z)
    perms.append((p_lz, False))
    # 3. Single-site shift (x+1, y) + spin flip (transpose F) -> preserves Néel AFM!
    p_sh = np.empty(N, dtype=np.int64)
    for i in range(N):
        x, y, z = int(lat.coords[i, 0]), int(lat.coords[i, 1]), int(lat.coords[i, 2])
        p_sh[i] = lat.site((x + 1) % lx, y, z)
    perms.append((p_sh, True))

    # Build equivalence classes via Union-Find over (i, j) pairs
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
                a = i * N + j
                b = (pj * N + pi) if do_T else (pi * N + pj)
                union(a, b)

    roots = {}
    tmap = np.empty((N, N), dtype=np.int64)
    for i in range(N):
        for j in range(N):
            r = find(i * N + j)
            if r not in roots:
                roots[r] = len(roots)
            tmap[i, j] = roots[r]
    tsign = np.ones((N, N), dtype=np.float64)
    return tmap, tsign, len(roots)


def init_bilayer_pairing_F(lat: BilayerLatticeVMC, n_p: int, t: float = 1.0,
                           tp: float = -0.2, t_perp: float = 1.5,
                           delta_rung: float = 0.45, delta_d: float = 0.25,
                           m_afm: float = 0.25, mu_shift: float = 0.0,
                           seed: int = 42) -> np.ndarray:
    """
    Mean-field Bogoliubov-de Gennes initialization for bilayer Hubbard model
    supporting BOTH interlayer rung-singlet s+- pairing (delta_rung) AND
    intralayer d-wave pairing (delta_d) + staggered AFM (m_afm).
    """
    N = lat.n_sites
    T = lat.build_hopping_matrix(t=t, tp=tp, t_perp=t_perp)
    evals = np.sort(np.linalg.eigvalsh(T))
    mu = 0.5 * (evals[n_p - 1] + evals[min(n_p, N - 1)]) + mu_shift

    h_up = T - mu * np.eye(N)
    h_dn = T - mu * np.eye(N)
    for i in range(N):
        x, y, z = int(lat.coords[i, 0]), int(lat.coords[i, 1]), int(lat.coords[i, 2])
        s = 1.0 if ((x + y + z) % 2 == 0) else -1.0
        h_up[i, i] -= m_afm * s
        h_dn[i, i] += m_afm * s

    Delta = np.zeros((N, N), dtype=np.float64)
    # Interlayer rung singlet pairing
    for (i0, i1, ph) in lat.rung_bonds:
        Delta[i0, i1] += delta_rung * ph
        Delta[i1, i0] += delta_rung * ph
    # Intralayer d-wave pairing
    for (a, b, ph) in lat.x_bonds:
        Delta[a, b] += delta_d * ph
        Delta[b, a] += delta_d * ph
    for (a, b, ph) in lat.y_bonds:
        Delta[a, b] -= delta_d * ph
        Delta[b, a] -= delta_d * ph

    H_bdg = np.zeros((2 * N, 2 * N), dtype=np.float64)
    H_bdg[:N, :N] = h_up
    H_bdg[N:, N:] = -h_dn
    H_bdg[:N, N:] = Delta
    H_bdg[N:, :N] = Delta.T

    ev, U_bdg = np.linalg.eigh(H_bdg)
    # Positive-energy quasiparticle columns (last N columns: v_k large for occupied eps_k < mu!)
    U_pos = U_bdg[:N, N:]
    V_pos = U_bdg[N:, N:]
    # F = (V_pos @ pinv(U_pos)) regularized so occupied Fermi sea gets large weight
    U_reg = U_pos.T @ U_pos + 1e-3 * np.eye(N)
    F = V_pos @ np.linalg.solve(U_reg, U_pos.T)
    F = F.T  # convention F[r_up, r_dn]
    rng = np.random.default_rng(seed)
    F += 0.01 * rng.standard_normal((N, N))
    F /= max(float(np.sqrt(np.mean(F * F))), 1e-8)
    return F


# =============================================================================
# EXTENDED NUMBA KERNELS (V, V_perp, & 1-STEP SUPERFLUID STIFFNESS)
# =============================================================================

@njit(cache=True)
def _pf_ext_diag_energy(n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                        U: float,
                        V: float, v_edge_a: np.ndarray, v_edge_b: np.ndarray,
                        V_perp: float, vp_edge_a: np.ndarray, vp_edge_b: np.ndarray) -> float:
    N = len(n_up_occ)
    docc = 0.0
    for i in range(N):
        docc += n_up_occ[i] * n_dn_occ[i]
    e = U * docc
    if abs(V) > 1e-15:
        nv = 0.0
        for k in range(len(v_edge_a)):
            a = v_edge_a[k]
            b = v_edge_b[k]
            nv += (n_up_occ[a] + n_dn_occ[a]) * (n_up_occ[b] + n_dn_occ[b])
        e += V * nv
    if abs(V_perp) > 1e-15:
        nvp = 0.0
        for k in range(len(vp_edge_a)):
            a = vp_edge_a[k]
            b = vp_edge_b[k]
            nvp += (n_up_occ[a] + n_dn_occ[a]) * (n_up_occ[b] + n_dn_occ[b])
        e += V_perp * nvp
    return e


@njit(cache=True)
def _pf_ext_onebody_local(idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
                          n_up_occ: np.ndarray, n_dn_occ: np.ndarray,
                          T_n: np.ndarray, T_s: np.ndarray,
                          X_sym: np.ndarray, Xinv_all: np.ndarray,
                          chi_sym: np.ndarray, logabs_all: np.ndarray,
                          sign_all: np.ndarray, weights: np.ndarray, Z_curr: float,
                          g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
                          alpha_dh: np.ndarray, use_dh: bool,
                          nn_nbrs: np.ndarray, nn_deg: np.ndarray,
                          nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
                          op_nbrs: np.ndarray, op_amp: np.ndarray, op_deg: np.ndarray) -> float:
    """
    Evaluate exact local value <x | O | Psi> / <x | Psi> for ANY real 1-body operator
        O = sum_{i, j, sigma} O_{i, j} c+_i,sigma c_j,sigma
    (symmetric kinetic/diamagnetic OR skew-symmetric paramagnetic current A!).
    Here op_nbrs[src, k] = dst, op_amp[src, k] = O[src, dst].
    """
    N = len(n_up_occ)
    n_p = len(r_up)
    ratios_tmp = np.empty(X_sym.shape[0], dtype=np.float64)
    empty1 = np.empty(0, dtype=np.float64)
    empty2 = np.empty((0, 0), dtype=np.float64)
    val = 0.0

    for a in range(n_p):
        src = r_up[a]
        deg = op_deg[src]
        for k_nb in range(deg):
            dst = op_nbrs[src, k_nb]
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
                        empty1, empty1, empty2, empty2, False
                    )
                    val += op_amp[src, k_nb] * r_pf * math.exp(dl)

    for b in range(n_p):
        src = r_dn[b]
        deg = op_deg[src]
        for k_nb in range(deg):
            dst = op_nbrs[src, k_nb]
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
                        empty1, empty1, empty2, empty2, False
                    )
                    val += op_amp[src, k_nb] * r_pf * math.exp(dl)

    return val


@njit(nogil=True, cache=True)
def _pf_ext_sr_sample_one_chain(
    r_up_init: np.ndarray, r_dn_init: np.ndarray,
    N: int, n_bar: float,
    X_sym: np.ndarray, chi_sym: np.ndarray,
    branch_perm: np.ndarray, branch_c: np.ndarray, branch_s: np.ndarray,
    g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
    alpha_dh: np.ndarray,
    dist_class: np.ndarray, n_dist_classes: int,
    use_jastrow: bool, use_spin_jastrow: bool, use_dh: bool, opt_F: bool,
    F_tying_map: np.ndarray, F_tying_sign: np.ndarray, n_F_params: int,
    nn_nbrs: np.ndarray, nn_deg: np.ndarray,
    nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
    U: float, V: float, v_edge_a: np.ndarray, v_edge_b: np.ndarray,
    V_perp: float, vp_edge_a: np.ndarray, vp_edge_b: np.ndarray,
    burn_in_sweeps: int, n_samples: int, thin_steps: int,
    seed: uint64,
    E_out: np.ndarray, O_out: np.ndarray,
    r_up_end: np.ndarray, r_dn_end: np.ndarray,
):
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
        if s % 8 == 7:
            _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
            Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

        e_diag = _pf_ext_diag_energy(n_up_occ, n_dn_occ, U, V, v_edge_a, v_edge_b,
                                     V_perp, vp_edge_a, vp_edge_b)
        e_kin = _pf_ext_onebody_local(
            idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            hop_nbrs, hop_amp, hop_deg
        )
        E_out[s] = e_diag + e_kin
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
def _pf_ext_measure_obs_one_chain(
    r_up_init: np.ndarray, r_dn_init: np.ndarray,
    N: int, n_bar: float,
    X_sym: np.ndarray, chi_sym: np.ndarray,
    g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
    alpha_dh: np.ndarray, use_dh: bool,
    nn_nbrs: np.ndarray, nn_deg: np.ndarray,
    nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
    bond_a: np.ndarray, bond_b: np.ndarray,
    rung_a: np.ndarray, rung_b: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
    U: float, V: float, v_edge_a: np.ndarray, v_edge_b: np.ndarray,
    V_perp: float, vp_edge_a: np.ndarray, vp_edge_b: np.ndarray,
    burn_in_sweeps: int, n_samples: int, thin_steps: int,
    compute_pairing: bool, compute_rung_pairing: bool,
    seed: uint64,
    E_out: np.ndarray, D_out: np.ndarray,
    n_site_acc: np.ndarray, sz_site_acc: np.ndarray,
    nn_acc: np.ndarray, szsz_acc: np.ndarray, sxy_acc: np.ndarray,
    phi_acc: np.ndarray, phi_rung_acc: np.ndarray,
    r_up_end: np.ndarray, r_dn_end: np.ndarray,
):
    rng_state = np.array([seed if seed != uint64(0) else uint64(88172645463325252)], dtype=np.uint64)
    r_up = r_up_init.copy()
    r_dn = r_dn_init.copy()
    n_p = len(r_up)
    n_bonds = len(bond_a)
    n_rungs = len(rung_a)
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

    n_site_acc[:] = 0.0
    sz_site_acc[:] = 0.0
    nn_acc[:, :] = 0.0
    szsz_acc[:, :] = 0.0
    sxy_acc[:, :] = 0.0
    phi_acc[:, :] = 0.0
    phi_rung_acc[:, :] = 0.0

    sxy_tmp = np.empty((N, N), dtype=np.float64)
    phi_tmp = np.empty((max(n_bonds, 1), max(n_bonds, 1)), dtype=np.float64)
    phi_r_tmp = np.empty((max(n_rungs, 1), max(n_rungs, 1)), dtype=np.float64)
    up_pos = np.full(N, -1, dtype=np.int64)
    dn_pos = np.full(N, -1, dtype=np.int64)

    for s in range(n_samples):
        Z_curr = _pf_mcmc_sweep(
            r_up, r_dn, idx, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            empty1, empty1, empty2, empty2, False, thin_steps, rng_state
        )
        if s % 6 == 5:
            _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
            Z_curr = _compute_branch_weights(chi_sym, logabs_all, sign_all, weights)

        e_diag = _pf_ext_diag_energy(n_up_occ, n_dn_occ, U, V, v_edge_a, v_edge_b,
                                     V_perp, vp_edge_a, vp_edge_b)
        e_kin = _pf_ext_onebody_local(
            idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            hop_nbrs, hop_amp, hop_deg
        )
        E_out[s] = e_diag + e_kin

        docc = 0.0
        for i in range(N):
            ni = float(n_up_occ[i] + n_dn_occ[i])
            szi = 0.5 * float(n_up_occ[i] - n_dn_occ[i])
            di = float(n_up_occ[i] * n_dn_occ[i])
            docc += di
            n_site_acc[i] += ni
            sz_site_acc[i] += szi
            sxy_acc[i, i] += 0.5 * (ni - 2.0 * di)
            for j in range(N):
                nj = float(n_up_occ[j] + n_dn_occ[j])
                szj = 0.5 * float(n_up_occ[j] - n_dn_occ[j])
                nn_acc[i, j] += ni * nj
                szsz_acc[i, j] += szi * szj
        D_out[s] = docc / float(N)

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

        if compute_pairing or compute_rung_pairing:
            up_pos[:] = -1
            dn_pos[:] = -1
            for a in range(n_p):
                up_pos[r_up[a]] = a
                dn_pos[r_dn[a]] = a

        if compute_pairing and n_bonds > 0:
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

        if compute_rung_pairing and n_rungs > 0:
            _pf_bond_pairing_matrix(
                idx, r_up, r_dn, n_up_occ, n_dn_occ, up_pos, dn_pos, T_n, T_s,
                X_sym, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
                g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                empty1, empty1, empty2, empty2, False,
                rung_a, rung_b, phi_r_tmp
            )
            for u in range(n_rungs):
                for v in range(n_rungs):
                    phi_rung_acc[u, v] += phi_r_tmp[u, v]

    inv_ns = 1.0 / float(n_samples)
    n_site_acc[:] *= inv_ns
    sz_site_acc[:] *= inv_ns
    nn_acc[:, :] *= inv_ns
    szsz_acc[:, :] *= inv_ns
    sxy_acc[:, :] *= inv_ns
    if compute_pairing:
        phi_acc[:, :] *= inv_ns
    if compute_rung_pairing:
        phi_rung_acc[:, :] *= inv_ns

    r_up_end[:] = r_up
    r_dn_end[:] = r_dn


@njit(cache=True)
def _pf_ext_local_stiffness_sample(
    idx: np.ndarray, r_up: np.ndarray, r_dn: np.ndarray,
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
    k_nbrs: np.ndarray, k_amp: np.ndarray, k_deg: np.ndarray,
    a_nbrs: np.ndarray, a_amp: np.ndarray, a_deg: np.ndarray,
    U: float, V: float, v_edge_a: np.ndarray, v_edge_b: np.ndarray,
    V_perp: float, vp_edge_a: np.ndarray, vp_edge_b: np.ndarray,
):
    """
    Compute exact local estimators for 1-step variational superfluid stiffness at x:
      - e_loc  = <x | H | Psi> / <x | Psi>
      - k_loc  = <x | K_dia | Psi> / <x | Psi>
      - a_loc  = <x | A_skew | Psi> / <x | Psi>   (where J = i * A_skew)
      - ha_loc = <x | H A_skew | Psi> / <x | Psi> = E_diag(x) a_loc + sum_{x'!=x} H_{x,x'} (Psi(x')/Psi(x)) a_loc(x')
    Then:
      <K_dia>      = E[k_loc] / N_w
      <v | v>      = E[a_loc^2]
      <v | H | v>  = E[a_loc * ha_loc]
      D_s^(1) / pi = <K_dia> - (2 / N_w) * (<v|v>)^2 / (<v|H|v> - E0 * <v|v>).
    """
    N = len(n_up_occ)
    n_p = len(r_up)
    G = X_sym.shape[0]
    empty1 = np.empty(0, dtype=np.float64)
    empty2 = np.empty((0, 0), dtype=np.float64)

    e_diag = _pf_ext_diag_energy(n_up_occ, n_dn_occ, U, V, v_edge_a, v_edge_b,
                                 V_perp, vp_edge_a, vp_edge_b)
    k_loc = _pf_ext_onebody_local(
        idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
        X_sym, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
        k_nbrs, k_amp, k_deg
    )
    a_loc = _pf_ext_onebody_local(
        idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
        X_sym, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
        g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
        nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
        a_nbrs, a_amp, a_deg
    )

    e_loc = e_diag
    ha_off = 0.0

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

                a_prime = _pf_ext_onebody_local(
                    idx_p, r_up_p, r_dn_p, n_up_p, n_dn_p, T_n_p, T_s_p,
                    X_sym, Xinv_all_p, chi_sym, logabs_p, sign_p, weights_p, Z_p,
                    g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
                    nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
                    a_nbrs, a_amp, a_deg
                )
                ha_off += contrib * a_prime

                if spin == 0:
                    r_up_p[p_idx] = src
                    n_up_p[src] = 1
                    n_up_p[dst] = 0
                else:
                    r_dn_p[p_idx] = src
                    n_dn_p[src] = 1
                    n_dn_p[dst] = 0

    ha_loc = e_diag * a_loc + ha_off
    return e_loc, k_loc, a_loc, ha_loc


@njit(nogil=True, cache=True)
def _pf_ext_stiffness_one_chain(
    r_up_init: np.ndarray, r_dn_init: np.ndarray,
    N: int, n_bar: float,
    X_sym: np.ndarray, chi_sym: np.ndarray,
    g_gutz: float, v_mat: np.ndarray, vs_mat: np.ndarray,
    alpha_dh: np.ndarray, use_dh: bool,
    nn_nbrs: np.ndarray, nn_deg: np.ndarray,
    nnn_nbrs: np.ndarray, nnn_deg: np.ndarray,
    hop_nbrs: np.ndarray, hop_amp: np.ndarray, hop_deg: np.ndarray,
    k_nbrs: np.ndarray, k_amp: np.ndarray, k_deg: np.ndarray,
    a_nbrs: np.ndarray, a_amp: np.ndarray, a_deg: np.ndarray,
    U: float, V: float, v_edge_a: np.ndarray, v_edge_b: np.ndarray,
    V_perp: float, vp_edge_a: np.ndarray, vp_edge_b: np.ndarray,
    burn_in_sweeps: int, n_samples: int, thin_steps: int,
    seed: uint64,
    E_out: np.ndarray, K_out: np.ndarray, A_out: np.ndarray, HA_out: np.ndarray,
    r_up_end: np.ndarray, r_dn_end: np.ndarray,
):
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

        el, kl, al, hal = _pf_ext_local_stiffness_sample(
            idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
            X_sym, X_all, Xinv_all, chi_sym, logabs_all, sign_all, weights, Z_curr,
            g_gutz, v_mat, vs_mat, alpha_dh, use_dh,
            nn_nbrs, nn_deg, nnn_nbrs, nnn_deg,
            hop_nbrs, hop_amp, hop_deg,
            k_nbrs, k_amp, k_deg,
            a_nbrs, a_amp, a_deg,
            U, V, v_edge_a, v_edge_b, V_perp, vp_edge_a, vp_edge_b
        )
        E_out[s] = el
        K_out[s] = kl
        A_out[s] = al
        HA_out[s] = hal

    r_up_end[:] = r_up
    r_dn_end[:] = r_dn


def _matrix_to_padded_csr(M: np.ndarray):
    N = M.shape[0]
    rows = []
    max_deg = 0
    for i in range(N):
        row = [(j, float(M[i, j])) for j in range(N) if abs(M[i, j]) > 1e-14]
        rows.append(row)
        max_deg = max(max_deg, len(row))
    max_deg = max(max_deg, 1)
    nbrs = np.full((N, max_deg), -1, dtype=np.int64)
    amp = np.zeros((N, max_deg), dtype=np.float64)
    deg = np.zeros(N, dtype=np.int64)
    for i, row in enumerate(rows):
        deg[i] = len(row)
        for k, (j, v) in enumerate(row):
            nbrs[i, k] = j
            amp[i, k] = v
    return nbrs, amp, deg


# =============================================================================
# EXTENDED SU(2) PFAFFIAN VMC SOLVER (SINGLE-LAYER V + BILAYER + STIFFNESS)
# =============================================================================

class ExtendedPfaffianVMC(PfaffianHubbardVMC):
    """
    Subclass of PfaffianHubbardVMC adding:
      - Extended nearest-neighbor interaction V (and bilayer V_perp, t_perp)
      - BilayerLatticeVMC support (including interlayer rung-singlet pairing P_perp(r))
      - Exact 1-step variational Superfluid Stiffness D_s^(1)/pi & Drude D^(1)/pi
        plus exact diamagnetic weight K_dia.
    """

    def __init__(
        self,
        lattice,
        n_up: int,
        n_dn: int,
        t: float = 1.0,
        tp: float = 0.0,
        t_perp: float = 0.0,
        U: float = 8.0,
        V: float = 0.0,
        V_perp: float = 0.0,
        n_beta: int = 3,
        spatial_perms: list | None = None,
        use_jastrow: bool = True,
        use_spin_jastrow: bool = False,
        use_dh: bool = True,
        opt_F: bool = True,
        F_tying_map: np.ndarray | None = None,
        F_tying_sign: np.ndarray | None = None,
        seed: int = 42,
    ):
        self.t_perp = float(t_perp)
        self.V = float(V)
        self.V_perp = float(V_perp)
        self.is_bilayer = isinstance(lattice, BilayerLatticeVMC)

        super().__init__(
            lattice=lattice, n_up=n_up, n_dn=n_dn,
            t=t, tp=tp, U=U, n_beta=n_beta,
            spatial_perms=spatial_perms,
            use_jastrow=use_jastrow, use_spin_jastrow=use_spin_jastrow,
            use_dh=use_dh, opt_F=opt_F,
            F_tying_map=F_tying_map, F_tying_sign=F_tying_sign,
            seed=seed,
        )

        # Override hopping table if bilayer t_perp != 0
        if self.is_bilayer:
            self.hop_nbrs, self.hop_amp, self.hop_deg = lattice.hopping_csr_arrays(
                t=self.t, tp=self.tp, t_perp=self.t_perp
            )
            self.rung_a = np.array([a for a, _, _ in lattice.rung_bonds], dtype=np.int64)
            self.rung_b = np.array([b for _, b, _ in lattice.rung_bonds], dtype=np.int64)
        else:
            self.rung_a = np.empty(0, dtype=np.int64)
            self.rung_b = np.empty(0, dtype=np.int64)

        # Unique undirected intralayer NN edges for V interaction
        self.v_edge_a = np.array([a for a, _, _ in lattice.nn_bonds], dtype=np.int64)
        self.v_edge_b = np.array([b for _, b, _ in lattice.nn_bonds], dtype=np.int64)
        self.vp_edge_a = self.rung_a.copy()
        self.vp_edge_b = self.rung_b.copy()

    def _build_oriented_hop_bonds(self):
        if self.is_bilayer:
            return self.lattice.build_oriented_hop_bonds(self.t, self.tp, self.t_perp)
        # Build oriented bonds for standard rectangular Lattice
        lat = self.lattice
        bonds = []
        for y in range(lat.ly):
            for x in range(lat.lx):
                i = lat.site(x, y)
                if abs(self.t) > 0.0:
                    for dx, dy in [(1, 0), (0, 1)]:
                        j, ph = lat._step(x, y, dx, dy)
                        if j >= 0 and j != i:
                            bonds.append((i, j, -self.t * ph, x, y, 0, dx, dy, 0))
                if abs(self.tp) > 0.0:
                    for dx, dy in [(1, 1), (1, -1)]:
                        j, ph = lat._step(x, y, dx, dy)
                        if j >= 0 and j != i:
                            bonds.append((i, j, -self.tp * ph, x, y, 0, dx, dy, 0))
        return bonds

    def _build_peierls_operators(self, alpha="x", q=(0.0, 0.0, 0.0), mode="cos"):
        if isinstance(alpha, str):
            ex, ey, ez = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[alpha]
        else:
            ex, ey, ez = float(alpha[0]), float(alpha[1]), float(alpha[2])
            nrm = math.sqrt(ex * ex + ey * ey + ez * ez)
            ex, ey, ez = ex / nrm, ey / nrm, ez / nrm
        qx, qy, qz = float(q[0]), float(q[1]), float(q[2])

        N = self.N
        K_mat = np.zeros((N, N), dtype=np.float64)
        A_mat = np.zeros((N, N), dtype=np.float64)
        for (i, j, amp, xi, yi, zi, dx, dy, dz) in self._build_oriented_hop_bonds():
            e_dot_del = ex * dx + ey * dy + ez * dz
            if abs(e_dot_del) < 1e-15:
                continue
            q_dot_mid = qx * (xi + 0.5 * dx) + qy * (yi + 0.5 * dy) + qz * (zi + 0.5 * dz)
            q_dot_del = qx * dx + qy * dy + qz * dz
            f_val = math.cos(q_dot_mid) if mode == "cos" else math.sin(q_dot_mid)
            gb = e_dot_del * f_val * _sinc_rad(0.5 * q_dot_del)
            if abs(gb) < 1e-15:
                continue
            k_amp = (-amp) * gb * gb
            K_mat[i, j] += k_amp
            K_mat[j, i] += k_amp
            a_amp = amp * gb
            A_mat[i, j] += a_amp
            A_mat[j, i] -= a_amp

        coords = self.lattice.coords
        if coords.shape[1] == 2:
            phases = qx * coords[:, 0] + qy * coords[:, 1]
        else:
            phases = qx * coords[:, 0] + qy * coords[:, 1] + qz * coords[:, 2]
        N_w = float(np.sum(np.cos(phases) ** 2)) if mode == "cos" else float(np.sum(np.sin(phases) ** 2))
        return K_mat, A_mat, N_w

    def sr_step(
        self,
        n_chains: int = 8,
        n_samples_per_chain: int = 80,
        burn_in_sweeps: int = 4,
        thin_factor: float = 0.8,
        lr: float = 0.05,
        diag_shift: float = 1e-2,
        max_fs_norm: float = 0.08,
    ) -> dict:
        t0 = time.perf_counter()
        self._ensure_walkers(n_chains)
        X_sym = self._build_X_sym()
        v_mat, vs_mat = self._build_jastrow_matrices()
        n_par = self.n_params
        thin_steps = max(int(round(thin_factor * 2 * self.n_p)), 6)

        E_all = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        O_all = np.empty((n_chains, n_samples_per_chain, n_par), dtype=np.float64)
        up_end = np.empty_like(self.walkers_up)
        dn_end = np.empty_like(self.walkers_dn)
        seeds = self.rng.integers(1, (1 << 62) - 1, size=n_chains, dtype=np.uint64)

        def _run(c):
            _pf_ext_sr_sample_one_chain(
                self.walkers_up[c], self.walkers_dn[c], self.N, self.n_bar,
                X_sym, self.chi_sym, self.branch_perm, self.branch_c, self.branch_s,
                self.g_gutz, v_mat, vs_mat, self.alpha_dh,
                self.dist_class, self.n_dist_classes,
                self.use_jastrow, self.use_spin_jastrow, self.use_dh, self.opt_F,
                self.F_tying_map, self.F_tying_sign, self.n_F_params,
                self.nn_nbrs, self.nn_deg, self.nnn_nbrs, self.nnn_deg,
                self.hop_nbrs, self.hop_amp, self.hop_deg,
                self.U, self.V, self.v_edge_a, self.v_edge_b,
                self.V_perp, self.vp_edge_a, self.vp_edge_b,
                burn_in_sweeps, n_samples_per_chain, thin_steps,
                seeds[c], E_all[c], O_all[c], up_end[c], dn_end[c],
            )

        if not _pf_ext_sr_sample_one_chain.signatures:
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
        E_mean = float(np.mean(E_flat))
        chain_means = np.mean(E_all, axis=1)
        E_err = float(np.std(chain_means, ddof=1) / math.sqrt(n_chains)) if n_chains > 1 else 0.0
        E_var = float(np.var(E_flat))

        O_mean = np.mean(O_flat, axis=0)
        dO = O_flat - O_mean[None, :]
        dE = E_flat - E_mean
        M_tot = float(len(E_flat))
        F_vec = -(dO.T @ dE) / M_tot
        S_mat = (dO.T @ dO) / M_tot

        S_diag = np.diag(S_mat)
        S_reg = S_mat + np.diag(diag_shift * np.maximum(S_diag, 1.0)) + 1e-6 * np.eye(n_par)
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
        # Clamp Gutzwiller & Jastrow to sane bounds
        theta[0] = float(np.clip(theta[0], -2.0, 5.0))
        self.set_params(theta)

        # Normalize F to unit RMS (gauge invariance of Pfaffian under F -> c*F)
        if self.opt_F:
            rms = float(np.sqrt(np.mean(self.F_tied * self.F_tied)))
            if rms > 1e-8:
                self.F_tied /= rms
                self._unpack_F_tied()

        return {
            "E_total": E_mean,
            "E_per_site": E_mean / self.N,
            "E_err": E_err / self.N,
            "E_var_per_site": E_var / self.N,
            "fs_norm": fs_norm,
            "elapsed": time.perf_counter() - t0,
        }

    def measure_observables(
        self,
        n_chains: int = 16,
        n_samples_per_chain: int = 180,
        burn_in_sweeps: int = 12,
        thin_factor: float = 1.1,
        compute_pairing: bool = True,
    ) -> dict:
        self._ensure_walkers(n_chains)
        X_sym = self._build_X_sym()
        v_mat, vs_mat = self._build_jastrow_matrices()
        N = self.N
        n_bonds = len(self.bond_a)
        n_rungs = len(self.rung_a)
        thin_steps = max(int(round(thin_factor * 2 * self.n_p)), 10)

        E_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        D_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        n_site_c = np.empty((n_chains, N), dtype=np.float64)
        sz_site_c = np.empty((n_chains, N), dtype=np.float64)
        nn_c = np.empty((n_chains, N, N), dtype=np.float64)
        szsz_c = np.empty((n_chains, N, N), dtype=np.float64)
        sxy_c = np.empty((n_chains, N, N), dtype=np.float64)
        phi_c = np.empty((n_chains, max(n_bonds, 1), max(n_bonds, 1)), dtype=np.float64)
        phi_rung_c = np.empty((n_chains, max(n_rungs, 1), max(n_rungs, 1)), dtype=np.float64)
        up_end = np.empty_like(self.walkers_up)
        dn_end = np.empty_like(self.walkers_dn)
        seeds = self.rng.integers(1, (1 << 62) - 1, size=n_chains, dtype=np.uint64)

        do_rung = bool(self.is_bilayer and compute_pairing and n_rungs > 0)

        def _run(c):
            _pf_ext_measure_obs_one_chain(
                self.walkers_up[c], self.walkers_dn[c], N, self.n_bar,
                X_sym, self.chi_sym, self.g_gutz, v_mat, vs_mat,
                self.alpha_dh, self.use_dh,
                self.nn_nbrs, self.nn_deg, self.nnn_nbrs, self.nnn_deg,
                self.bond_a, self.bond_b, self.rung_a, self.rung_b,
                self.hop_nbrs, self.hop_amp, self.hop_deg,
                self.U, self.V, self.v_edge_a, self.v_edge_b,
                self.V_perp, self.vp_edge_a, self.vp_edge_b,
                burn_in_sweeps, n_samples_per_chain, thin_steps,
                compute_pairing, do_rung, seeds[c],
                E_c[c], D_c[c], n_site_c[c], sz_site_c[c],
                nn_c[c], szsz_c[c], sxy_c[c], phi_c[c], phi_rung_c[c],
                up_end[c], dn_end[c],
            )

        if not _pf_ext_measure_obs_one_chain.signatures:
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

        ss_c = szsz_c + sxy_c
        S2_chains = np.sum(ss_c, axis=(1, 2))
        S2_mean = float(np.mean(S2_chains))
        S2_err = float(np.std(S2_chains, ddof=1) / math.sqrt(n_chains))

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
            "E_var_per_site": float(np.var(E_c)) / N,
            "double_occ": D_mean,
            "double_occ_err": D_err,
            "S_total_sq": S2_mean,
            "S_total_sq_err": S2_err,
            "S_q": np.mean(S_q_c, axis=0).tolist(),
            "S_q_err": (np.std(S_q_c, axis=0, ddof=1) / math.sqrt(n_chains)).tolist(),
            "N_q": np.mean(N_q_c, axis=0).tolist(),
            "N_q_err": (np.std(N_q_c, axis=0, ddof=1) / math.sqrt(n_chains)).tolist(),
        }

        if self.is_bilayer:
            rung_ss_c = np.mean([ss_c[:, a, b] for a, b, _ in self.lattice.rung_bonds], axis=0)
            res["rung_S_dot_S"] = float(np.mean(rung_ss_c))
            res["rung_S_dot_S_err"] = float(np.std(rung_ss_c, ddof=1) / math.sqrt(n_chains))

        if compute_pairing:
            res.update(self._postprocess_pairing_ext(phi_c[:, :n_bonds, :n_bonds]))
            if do_rung:
                dp = {}
                for u in range(n_rungs):
                    i0 = int(self.rung_a[u])
                    for v in range(n_rungs):
                        j0 = int(self.rung_a[v])
                        r = str(round(math.sqrt(self.lattice.dist_sq[i0, j0]), 6))
                        dp.setdefault(r, []).append((u, v))
                p_perp, p_perp_e = {}, {}
                for r, pairs in sorted(dp.items(), key=lambda x: float(x[0])):
                    vals = np.mean([phi_rung_c[:, u, v] for u, v in pairs], axis=0)
                    p_perp[r] = float(np.mean(vals))
                    p_perp_e[r] = float(np.std(vals, ddof=1) / math.sqrt(n_chains))
                res["P_perp_by_r"] = p_perp
                res["P_perp_err_by_r"] = p_perp_e

        return res

    def _postprocess_pairing_ext(self, phi_c: np.ndarray) -> dict:
        """Same-layer d-wave P_d(r) and Phi_xy(r) (handles both single-layer and bilayer)."""
        if not self.is_bilayer:
            return self._postprocess_pairing(phi_c)
        n_chains = phi_c.shape[0]
        N = self.N
        bond_idx = {}
        for idx, (a, b, _) in enumerate(self.lattice.nn_bonds):
            bond_idx[(a, b)] = idx
            bond_idx[(b, a)] = idx
        P_d_c = np.zeros((n_chains, N, N), dtype=np.float64)
        for i in range(N):
            for j in range(N):
                if self.lattice.coords[i, 2] != self.lattice.coords[j, 2]:
                    continue
                acc = np.zeros(n_chains, dtype=np.float64)
                for ni, si in self.lattice.site_dwave[i]:
                    bi = bond_idx[(i, ni)]
                    for nj, sj in self.lattice.site_dwave[j]:
                        bj = bond_idx[(j, nj)]
                        acc += (si * sj) * phi_c[:, bi, bj]
                P_d_c[:, i, j] = 0.25 * acc
        dist_pairs = {}
        for i in range(N):
            for j in range(N):
                if self.lattice.coords[i, 2] == self.lattice.coords[j, 2]:
                    r = str(round(math.sqrt(self.lattice.dist_sq[i, j]), 6))
                    dist_pairs.setdefault(r, []).append((i, j))
        P_d_by_r, P_d_err = {}, {}
        for r, pairs in sorted(dist_pairs.items(), key=lambda x: float(x[0])):
            vals = np.mean([P_d_c[:, i, j] for i, j in pairs], axis=0)
            P_d_by_r[r] = float(np.mean(vals))
            P_d_err[r] = float(np.std(vals, ddof=1) / math.sqrt(n_chains))

        x_bonds = [(bond_idx[(a, b)], a) for a, b, _ in self.lattice.x_bonds]
        y_bonds = [(bond_idx[(a, b)], a) for a, b, _ in self.lattice.y_bonds]
        dp = {}
        for ia, sa in x_bonds:
            for ib, sb in y_bonds:
                if self.lattice.coords[sa, 2] == self.lattice.coords[sb, 2]:
                    r = str(round(math.sqrt(self.lattice.dist_sq[sa, sb]), 6))
                    dp.setdefault(r, []).append((ia, ib))
        pxy, pxy_e = {}, {}
        for r, pairs in sorted(dp.items(), key=lambda x: float(x[0])):
            vals = np.mean([phi_c[:, ia, ib] for ia, ib in pairs], axis=0)
            pxy[r] = float(np.mean(vals))
            pxy_e[r] = float(np.std(vals, ddof=1) / math.sqrt(n_chains))
        return {
            "P_d_by_r": P_d_by_r,
            "P_d_err_by_r": P_d_err,
            "Phi_xy_by_r": pxy,
            "Phi_xy_err_by_r": pxy_e,
        }

    def measure_stiffness_1step(
        self,
        alpha="x",
        q=(0.0, 0.0, 0.0),
        mode: str = "cos",
        n_chains: int = 16,
        n_samples_per_chain: int = 120,
        burn_in_sweeps: int = 10,
        thin_factor: float = 1.0,
    ) -> dict:
        """
        Compute exact Diamagnetic Kinetic Weight K_dia AND 1-Step Variational
        Superfluid Stiffness D_s^(1) / pi with block-jackknife error bars:
            D_s^(1) / pi = <K_dia> - (2 / N_w) * (<v|v>)^2 / (<v | (H - E0) | v>).
        """
        t0 = time.perf_counter()
        self._ensure_walkers(n_chains)
        X_sym = self._build_X_sym()
        v_mat, vs_mat = self._build_jastrow_matrices()
        K_mat, A_mat, N_w = self._build_peierls_operators(alpha=alpha, q=q, mode=mode)
        k_nbrs, k_amp, k_deg = _matrix_to_padded_csr(K_mat)
        a_nbrs, a_amp, a_deg = _matrix_to_padded_csr(A_mat)

        thin_steps = max(int(round(thin_factor * 2 * self.n_p)), 10)
        E_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        K_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        A_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        HA_c = np.empty((n_chains, n_samples_per_chain), dtype=np.float64)
        up_end = np.empty_like(self.walkers_up)
        dn_end = np.empty_like(self.walkers_dn)
        seeds = self.rng.integers(1, (1 << 62) - 1, size=n_chains, dtype=np.uint64)

        def _run(c):
            _pf_ext_stiffness_one_chain(
                self.walkers_up[c], self.walkers_dn[c], self.N, self.n_bar,
                X_sym, self.chi_sym, self.g_gutz, v_mat, vs_mat,
                self.alpha_dh, self.use_dh,
                self.nn_nbrs, self.nn_deg, self.nnn_nbrs, self.nnn_deg,
                self.hop_nbrs, self.hop_amp, self.hop_deg,
                k_nbrs, k_amp, k_deg,
                a_nbrs, a_amp, a_deg,
                self.U, self.V, self.v_edge_a, self.v_edge_b,
                self.V_perp, self.vp_edge_a, self.vp_edge_b,
                burn_in_sweeps, n_samples_per_chain, thin_steps,
                seeds[c], E_c[c], K_c[c], A_c[c], HA_c[c],
                up_end[c], dn_end[c],
            )

        if not _pf_ext_stiffness_one_chain.signatures:
            _run(0)
            futs = [_EXECUTOR.submit(_run, c) for c in range(1, n_chains)]
        else:
            futs = [_EXECUTOR.submit(_run, c) for c in range(n_chains)]
        for f in futs:
            f.result()

        self.walkers_up = up_end
        self.walkers_dn = dn_end

        def _calc(e_arr, k_arr, a_arr, ha_arr):
            e0 = float(np.mean(e_arr))
            k_dia = float(np.mean(k_arr)) / N_w
            v2 = float(np.mean(a_arr * a_arr))
            vhv = float(np.mean(a_arr * ha_arr)) - e0 * v2
            lam1 = (2.0 / N_w) * (v2 * v2 / vhv) if vhv > 1e-12 else 0.0
            ds1 = k_dia - lam1
            return e0 / self.N, k_dia, lam1, ds1, v2 / N_w, vhv / N_w

        e_full, k_full, lam_full, ds_full, v2_full, vhv_full = _calc(E_c, K_c, A_c, HA_c)

        # Leave-one-chain-out jackknife error bars
        jk_k, jk_lam, jk_ds, jk_e = [], [], [], []
        for c in range(n_chains):
            mask = np.ones(n_chains, dtype=bool)
            mask[c] = False
            ec, kc, lc, dsc, _, _ = _calc(E_c[mask], K_c[mask], A_c[mask], HA_c[mask])
            jk_e.append(ec)
            jk_k.append(kc)
            jk_lam.append(lc)
            jk_ds.append(dsc)

        def _jk_err(vals):
            arr = np.asarray(vals)
            m = float(np.mean(arr))
            return math.sqrt(((n_chains - 1.0) / n_chains) * float(np.sum((arr - m) ** 2)))

        return {
            "E_per_site": e_full,
            "E_per_site_err": _jk_err(jk_e),
            "K_dia": k_full,
            "K_dia_err": _jk_err(jk_k),
            "Lambda_1step": lam_full,
            "Lambda_1step_err": _jk_err(jk_lam),
            "D_over_pi_1step": ds_full,
            "D_over_pi_1step_err": _jk_err(jk_ds),
            "A_loc_mean": float(np.mean(A_c)),
            "v2_over_Nw": v2_full,
            "vHv_over_Nw": vhv_full,
            "elapsed_s": time.perf_counter() - t0,
        }
