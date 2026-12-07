"""
Exact Diagonalization (ED) Superfluid Stiffness & Phase-Coherence Engine
for Single-Layer Extended (t-t'-U-V), Tilted C4 Betts-10, and Bilayer
(t-t'-t_perp-U-V) Hubbard Models.

Implements:
  1. ExtendedLattice (single-layer Lx x Ly & bilayer Lx x Ly x 2) and
     Betts10Lattice (exact C4-symmetric 10-site tilted square cluster
     R1=(3,1), R2=(-1,3), gold-standard cuprate ED cluster, dim=44,100 at n=0.80).
  2. Precomputed-diagonal parallel Numba Kronecker-sum Hamiltonian matvec for
     H = -sum t_ij (c+_i c_j + h.c.) + U sum n_i,up n_i,dn
         + V sum_<i,j>_intra n_i n_j + V_perp sum_<i,j>_rung n_i n_j.
  3. Exact gauge-invariant Transverse Meissner Superfluid Stiffness D_s / pi
     and Kohn Drude Weight D / pi for arbitrary polarization unit vector e_hat
     and wavevector q via real-arithmetic Projected Conjugate Gradient resolvent:
         D_resp(e_hat, q) / pi = (1 / N_w) [ <K_dia> - 2 <v | (H - E0)^(-1) | v> ]
     plus exact 1-step variational current-response bound D_resp^(1) / pi.
  4. Independent complex-Hermitian Peierls-twist ED solver for machine-precision
     finite-difference verification and flux-quantization curves E(Phi).
  5. Exact Cooper pair binding energy Delta_pair = E(Ne) + E(Ne-2) - 2 E(Ne-1),
     charge compressibility gap Delta_c2, intralayer d-wave pairing P_d(r) &
     Phi_xy(r), and bilayer interlayer rung-singlet pairing P_perp(r).
"""

import math
import time
import numpy as np
from numba import njit, prange
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

from ed import (
    generate_fock_states,
    _popcount,
    _fermion_sign_between,
    _binary_search,
    _compute_diag_observables,
    _compute_two_body_up_dn,
    _compute_s_plus_s_minus_matrix,
    build_spin_kinetic_csr,
)


def _sinc_rad(u: float) -> float:
    """Exact sin(u)/u in radians with smooth limit 1 at u -> 0."""
    if abs(u) < 1e-12:
        return 1.0 - (u * u) / 6.0
    return math.sin(u) / u


class ExtendedLattice:
    """
    Single-layer (Lx x Ly) or Bilayer (Lx x Ly x 2) lattice with exact
    oriented bond displacements for gauge-invariant Peierls phases.

    Site indexing: site = z * (lx * ly) + y * lx + x, with z in {0, ..., n_layers-1}.
    """

    def __init__(self, lx: int, ly: int, n_layers: int = 1,
                 bc_x: str = "PBC", bc_y: str = "PBC"):
        self.lx = int(lx)
        self.ly = int(ly)
        self.n_layers = int(n_layers)
        assert self.n_layers in (1, 2), "n_layers must be 1 or 2"
        self.n_plane = self.lx * self.ly
        self.n_sites = self.n_plane * self.n_layers
        self.bc_x = bc_x.upper()
        self.bc_y = bc_y.upper()
        assert self.bc_x in ("PBC", "APBC", "OBC")
        assert self.bc_y in ("PBC", "APBC", "OBC")
        self.name = f"{lx}x{ly}x{n_layers}({self.bc_x},{self.bc_y})"

        self.coords = np.zeros((self.n_sites, 3), dtype=np.int64)
        for z in range(self.n_layers):
            for y in range(self.ly):
                for x in range(self.lx):
                    i = self.site(x, y, z)
                    self.coords[i] = (x, y, z)

        self._build_bonds()
        self._build_distances()
        self._build_pairing_bonds()

    def site(self, x: int, y: int, z: int = 0) -> int:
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
        self.nn_oriented = []    # (i, j, phase, x_i, y_i, z_i, dx, dy, dz)
        self.nnn_oriented = []   # (i, j, phase, x_i, y_i, z_i, dx, dy, dz)
        self.rung_oriented = []  # (i, j, 1.0,   x_i, y_i, 0,   0,  0,  1)

        for z in range(self.n_layers):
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

        if self.n_layers == 2:
            for y in range(self.ly):
                for x in range(self.lx):
                    i0 = self.site(x, y, 0)
                    i1 = self.site(x, y, 1)
                    self.rung_oriented.append((i0, i1, 1.0, x, y, 0, 0, 0, 1))

        nn_v_set = set()
        for (i, j, *_rest) in self.nn_oriented:
            a, b = (i, j) if i < j else (j, i)
            nn_v_set.add((a, b))
        self.nn_v_edges = sorted(nn_v_set)
        self.rung_v_edges = [(i0, i1) for (i0, i1, *_rest) in self.rung_oriented]

        nn_map = {}
        for (i, j, ph, *_rest) in self.nn_oriented:
            a, b = (i, j) if i < j else (j, i)
            nn_map[(a, b)] = nn_map.get((a, b), 0.0) + ph
        self.nn_bonds = [(a, b, ph) for (a, b), ph in sorted(nn_map.items()) if abs(ph) > 1e-12]

    def _build_distances(self):
        self.dist_sq_2d = np.zeros((self.n_sites, self.n_sites), dtype=np.float64)
        for i in range(self.n_sites):
            xi, yi = int(self.coords[i, 0]), int(self.coords[i, 1])
            for j in range(self.n_sites):
                xj, yj = int(self.coords[j, 0]), int(self.coords[j, 1])
                adx = min(abs(xj - xi), self.lx - abs(xj - xi)) if self.bc_x != "OBC" else abs(xj - xi)
                ady = min(abs(yj - yi), self.ly - abs(yj - yi)) if self.bc_y != "OBC" else abs(yj - yi)
                self.dist_sq_2d[i, j] = float(adx * adx + ady * ady)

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
        self.rung_bonds = [(i0, i1, 1.0) for (i0, i1, *_rest) in self.rung_oriented]

    def build_oriented_hop_bonds(self, t: float = 1.0, tp: float = 0.0, t_perp: float = 0.0):
        bonds = []
        if abs(t) > 0.0:
            for (i, j, ph, x, y, z, dx, dy, dz) in self.nn_oriented:
                bonds.append((i, j, -t * ph, x, y, z, dx, dy, dz))
        if abs(tp) > 0.0:
            for (i, j, ph, x, y, z, dx, dy, dz) in self.nnn_oriented:
                bonds.append((i, j, -tp * ph, x, y, z, dx, dy, dz))
        if self.n_layers == 2 and abs(t_perp) > 0.0:
            for (i, j, ph, x, y, z, dx, dy, dz) in self.rung_oriented:
                bonds.append((i, j, -t_perp * ph, x, y, z, dx, dy, dz))
        return bonds

    def build_hopping_matrix(self, t: float = 1.0, tp: float = 0.0, t_perp: float = 0.0) -> np.ndarray:
        T = np.zeros((self.n_sites, self.n_sites), dtype=np.float64)
        for (i, j, amp, *_rest) in self.build_oriented_hop_bonds(t, tp, t_perp):
            T[i, j] += amp
            T[j, i] += amp
        return T

    def momentum_points(self):
        """Return list of commensurate 2D wavevectors (qx, qy)."""
        pts = []
        for mx in range(self.lx):
            for my in range(self.ly):
                pts.append((2.0 * math.pi * mx / self.lx, 2.0 * math.pi * my / self.ly))
        return pts


class Betts10Lattice:
    """
    Exact C4-symmetric 10-site tilted square cluster (Betts-10):
      Superlattice translation vectors: R1 = (3, 1), R2 = (-1, 3), det = 10.
      bc = 'PBC'  -> periodic along R1, R2 (closed shells at N_sigma = 1, 5).
      bc = 'APBC' -> antiperiodic along BOTH R1, R2 (100% C4-symmetric, 100% real,
                     EXACT CLOSED SHELL at N_sigma = 4 -> n = 8/10 = 0.80 optimal
                     cuprate doping, and includes the (pi,0)/(0,pi) antinodes!).
      Allowed momentum transfers q_m = m * (2*pi/10) * (3, 1) mod 2*pi (same for PBC/APBC).
      Exact longitudinal polarization: e_par  = ( 3, 1) / sqrt(10)  (D_long == 0!)
      Exact transverse polarization:   e_perp = (-1, 3) / sqrt(10)  (Meissner D_s!)
    """

    def __init__(self, bc: str = "APBC"):
        self.bc = bc.upper()
        assert self.bc in ("PBC", "APBC"), f"Invalid Betts10 bc: {bc}"
        self.n_layers = 1
        self.n_sites = 10
        self.n_plane = 10
        self.lx = 10
        self.ly = 1
        self.name = f"Betts10_C4_{self.bc}"

        best = {}
        for x in range(-4, 5):
            for y in range(-4, 5):
                cid = (x - 3 * y) % 10
                r2 = x * x + y * y
                if cid not in best or r2 < best[cid][0]:
                    best[cid] = (r2, x, y)

        self.coords = np.zeros((10, 3), dtype=np.int64)
        for cid in range(10):
            _, x, y = best[cid]
            self.coords[cid] = (x, y, 0)

        self.nn_oriented = []
        self.nnn_oriented = []
        self.rung_oriented = []
        self.x_bonds = []
        self.y_bonds = []
        self.site_dwave = []

        for i in range(10):
            xi, yi = int(self.coords[i, 0]), int(self.coords[i, 1])
            for dx, dy in [(1, 0), (0, 1)]:
                j, ph = self._step(xi, yi, dx, dy)
                self.nn_oriented.append((i, j, ph, xi, yi, 0, dx, dy, 0))
                if dx == 1:
                    self.x_bonds.append((i, j, ph))
                else:
                    self.y_bonds.append((i, j, ph))
            for dx, dy in [(1, 1), (1, -1)]:
                j, ph = self._step(xi, yi, dx, dy)
                self.nnn_oriented.append((i, j, ph, xi, yi, 0, dx, dy, 0))
            d_list = []
            for dx, dy, sgn in [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0)]:
                nb, ph = self._step(xi, yi, dx, dy)
                d_list.append((nb, sgn * ph))
            self.site_dwave.append(d_list)

        self.nn_v_edges = sorted({(min(i, j), max(i, j)) for (i, j, *_r) in self.nn_oriented})
        self.rung_v_edges = []
        # Store unique undirected NN bonds with canonical phase
        nn_map = {}
        for (i, j, ph, *_r) in self.nn_oriented:
            a, b = (i, j) if i < j else (j, i)
            nn_map[(a, b)] = ph
        self.nn_bonds = [(a, b, ph) for (a, b), ph in sorted(nn_map.items())]
        self.rung_bonds = []

        self.dist_sq_2d = np.zeros((10, 10), dtype=np.float64)
        for i in range(10):
            xi, yi = int(self.coords[i, 0]), int(self.coords[i, 1])
            for j in range(10):
                xj, yj = int(self.coords[j, 0]), int(self.coords[j, 1])
                best_r2 = 1e9
                for n1 in range(-2, 3):
                    for n2 in range(-2, 3):
                        dx = (xj - xi) + 3 * n1 - 1 * n2
                        dy = (yj - yi) + 1 * n1 + 3 * n2
                        r2 = dx * dx + dy * dy
                        if r2 < best_r2:
                            best_r2 = r2
                self.dist_sq_2d[i, j] = float(best_r2)

    @staticmethod
    def _wrap(x: int, y: int) -> int:
        return (x - 3 * y) % 10

    def _step(self, xi: int, yi: int, dx: int, dy: int):
        nx, ny = xi + dx, yi + dy
        j = self._wrap(nx, ny)
        if self.bc == "PBC":
            return j, 1.0
        xj, yj = int(self.coords[j, 0]), int(self.coords[j, 1])
        Dx, Dy = nx - xj, ny - yj
        n1 = (3 * Dx + Dy) // 10
        n2 = (-Dx + 3 * Dy) // 10
        ph = -1.0 if ((n1 + n2) & 1) else 1.0
        return j, ph

    def build_oriented_hop_bonds(self, t: float = 1.0, tp: float = 0.0, t_perp: float = 0.0):
        bonds = []
        if abs(t) > 0.0:
            for (i, j, ph, x, y, z, dx, dy, dz) in self.nn_oriented:
                bonds.append((i, j, -t * ph, x, y, z, dx, dy, dz))
        if abs(tp) > 0.0:
            for (i, j, ph, x, y, z, dx, dy, dz) in self.nnn_oriented:
                bonds.append((i, j, -tp * ph, x, y, z, dx, dy, dz))
        return bonds

    def build_hopping_matrix(self, t: float = 1.0, tp: float = 0.0, t_perp: float = 0.0) -> np.ndarray:
        T = np.zeros((10, 10), dtype=np.float64)
        for (i, j, amp, *_rest) in self.build_oriented_hop_bonds(t, tp, t_perp):
            T[i, j] += amp
            T[j, i] += amp
        return T

    def momentum_points(self):
        """
        All 10 commensurate 2D Brillouin-zone momenta of Betts-10:
          q_m = m * (2*pi/10) * (1, -3)  (mapped into (-pi, pi]^2).
        Check: q_m . R1 = m*(2*pi/10)*(3 - 3) = 0; q_m . R2 = m*(2*pi/10)*(-1 - 9) = -2*pi*m!
        Wait: check (3, 1): (3, 1) . R1 = 10, (3, 1) . R2 = 0 -> q_m = m*(2*pi/10)*(3, 1)!
        Since 3*(3,1) = (9, 3) ~ (-1, 3) mod 10, all 10 multiples m=0..9 generate the ENTIRE BZ!
        """
        pts = []
        for m in range(10):
            qx = ((m * 3) % 10) * (2.0 * math.pi / 10.0)
            qy = ((m * 1) % 10) * (2.0 * math.pi / 10.0)
            # Wrap to (-pi, pi]
            if qx > math.pi + 1e-12:
                qx -= 2.0 * math.pi
            if qy > math.pi + 1e-12:
                qy -= 2.0 * math.pi
            pts.append((qx, qy))
        return pts

    def min_q_and_polarizations(self):
        """
        Smallest nonzero commensurate wavevector q_min = (2*pi/10)*(3, 1) (|q|=2*pi/sqrt(10))
        Wait: m=3 gives q = (2*pi/10)*(-1, 3) (same |q|), m=1 gives (2*pi/10)*(3, 1),
        AND what about m=2? (2*pi/10)*(6, 2) = (2*pi/10)*(-4, 2) (|q|=sqrt(20)).
        Smallest is m=1: q_1 = (2*pi/10)*(1, 3)? Check: (1,3).R1 = 6 != 0 mod 10!
        Wait: check dot products with R1=(3,1), R2=(-1,3):
          q = (2*pi/10)*(3, 1): q.R1 = 2*pi*(9+1)/10 = 2*pi, q.R2 = 2*pi*(-3+3)/10 = 0! Exact!
          Length |q| = (2*pi/10)*sqrt(10) = 2*pi/sqrt(10)!
        Unit vectors:
          e_par  = ( 3/sqrt(10), 1/sqrt(10), 0)   (longitudinal: D_long == 0!)
          e_perp = (-1/sqrt(10), 3/sqrt(10), 0)   (transverse Meissner: D_s!)
        """
        inv_s10 = 1.0 / math.sqrt(10.0)
        q_min = (2.0 * math.pi * 3.0 / 10.0, 2.0 * math.pi * 1.0 / 10.0, 0.0)
        e_par = (3.0 * inv_s10, 1.0 * inv_s10, 0.0)
        e_perp = (-1.0 * inv_s10, 3.0 * inv_s10, 0.0)
        return q_min, e_par, e_perp


# ---------------------------------------------------------------------------
# Fast precomputed-diagonal Numba kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def _precompute_v_tables(states_up: np.ndarray, states_dn: np.ndarray,
                         edges_a: np.ndarray, edges_b: np.ndarray, n_sites: int):
    d_up = len(states_up)
    d_dn = len(states_dn)
    n_e = len(edges_a)

    v_uu = np.zeros(d_up, dtype=np.int64)
    v_dd = np.zeros(d_dn, dtype=np.int64)
    b0 = np.zeros(d_up, dtype=np.int64)
    b1 = np.zeros(d_up, dtype=np.int64)
    b2 = np.zeros(d_up, dtype=np.int64)
    b3 = np.zeros(d_up, dtype=np.int64)

    for a in range(d_up):
        st = states_up[a]
        cnt = 0
        deg = np.zeros(n_sites, dtype=np.int64)
        for e in range(n_e):
            u = edges_a[e]
            v = edges_b[e]
            ou = (st >> u) & 1
            ov = (st >> v) & 1
            cnt += ou & ov
            if ou:
                deg[v] += 1
            if ov:
                deg[u] += 1
        v_uu[a] = cnt
        m0 = 0
        m1 = 0
        m2 = 0
        m3 = 0
        for s in range(n_sites):
            d = deg[s]
            if d & 1:
                m0 |= (1 << s)
            if d & 2:
                m1 |= (1 << s)
            if d & 4:
                m2 |= (1 << s)
            if d & 8:
                m3 |= (1 << s)
        b0[a] = m0
        b1[a] = m1
        b2[a] = m2
        b3[a] = m3

    for b in range(d_dn):
        st = states_dn[b]
        cnt = 0
        for e in range(n_e):
            u = edges_a[e]
            v = edges_b[e]
            cnt += ((st >> u) & 1) & ((st >> v) & 1)
        v_dd[b] = cnt

    return v_uu, v_dd, b0, b1, b2, b3


@njit(parallel=True, cache=True)
def _build_full_diag(
    states_up: np.ndarray, states_dn: np.ndarray,
    U: float,
    V: float, v_uu: np.ndarray, v_dd: np.ndarray,
    vb0: np.ndarray, vb1: np.ndarray, vb2: np.ndarray, vb3: np.ndarray,
    V_perp: float, vp_uu: np.ndarray, vp_dd: np.ndarray, vpb0: np.ndarray,
) -> np.ndarray:
    """Precompute exact (d_up, d_dn) diagonal energy array once (~5 MB for 3x4, ~0.35 MB for Betts-10)."""
    d_up = len(states_up)
    d_dn = len(states_dn)
    diag = np.empty((d_up, d_dn), dtype=np.float64)
    has_V = abs(V) > 1e-15
    has_Vp = abs(V_perp) > 1e-15

    for a in prange(d_up):
        st_u = states_up[a]
        vu_a = v_uu[a] if has_V else 0
        m0 = vb0[a] if has_V else 0
        m1 = vb1[a] if has_V else 0
        m2 = vb2[a] if has_V else 0
        m3 = vb3[a] if has_V else 0
        vpu_a = vp_uu[a] if has_Vp else 0
        mp0 = vpb0[a] if has_Vp else 0
        for b in range(d_dn):
            st_d = states_dn[b]
            e_d = U * _popcount(st_u & st_d)
            if has_V:
                n_v = vu_a + v_dd[b] + _popcount(m0 & st_d)
                if m1:
                    n_v += 2 * _popcount(m1 & st_d)
                if m2:
                    n_v += 4 * _popcount(m2 & st_d)
                if m3:
                    n_v += 8 * _popcount(m3 & st_d)
                e_d += V * n_v
            if has_Vp:
                n_vp = vpu_a + vp_dd[b] + _popcount(mp0 & st_d)
                e_d += V_perp * n_vp
            diag[a, b] = e_d
    return diag


@njit(parallel=True, cache=True)
def _apply_hubbard_precomp_diag_real(
    M: np.ndarray, H_diag: np.ndarray,
    up_indptr: np.ndarray, up_indices: np.ndarray, up_data: np.ndarray,
    dn_indptr: np.ndarray, dn_indices: np.ndarray, dn_data: np.ndarray,
) -> np.ndarray:
    """Fast parallel Kronecker-sum matvec using precomputed H_diag."""
    d_up, d_dn = M.shape
    out = np.empty((d_up, d_dn), dtype=np.float64)

    for a in prange(d_up):
        # 1. Diagonal + Spin-down hopping (row-contiguous access on M[a, :])
        for b in range(d_dn):
            acc = H_diag[a, b] * M[a, b]
            sd = dn_indptr[b]
            ed = dn_indptr[b + 1]
            for ptr in range(sd, ed):
                acc += M[a, dn_indices[ptr]] * dn_data[ptr]
            out[a, b] = acc

        # 2. Spin-up hopping: sum_k H_up[a, k] * M[k, b] (contiguous inner loop over b!)
        su = up_indptr[a]
        eu = up_indptr[a + 1]
        for ptr in range(su, eu):
            k = up_indices[ptr]
            val = up_data[ptr]
            for b in range(d_dn):
                out[a, b] += val * M[k, b]
    return out


@njit(parallel=True, cache=True)
def _apply_onebody_kronecker_real(
    M: np.ndarray,
    up_indptr: np.ndarray, up_indices: np.ndarray, up_data: np.ndarray,
    dn_indptr: np.ndarray, dn_indices: np.ndarray, dn_data: np.ndarray,
) -> np.ndarray:
    """Apply (O_up (x) I + I (x) O_dn) to M for ANY real matrix O (symmetric or skew-symmetric)."""
    d_up, d_dn = M.shape
    out = np.zeros((d_up, d_dn), dtype=np.float64)
    for a in prange(d_up):
        for b in range(d_dn):
            sd = dn_indptr[b]
            ed = dn_indptr[b + 1]
            acc = 0.0
            for ptr in range(sd, ed):
                acc += M[a, dn_indices[ptr]] * dn_data[ptr]
            out[a, b] = acc
        su = up_indptr[a]
        eu = up_indptr[a + 1]
        for ptr in range(su, eu):
            k = up_indices[ptr]
            val = up_data[ptr]
            for b in range(d_dn):
                out[a, b] += val * M[k, b]
    return out


@njit(cache=True)
def _build_spin_hop_coo_complex(states: np.ndarray, hop_src: np.ndarray,
                                hop_dst: np.ndarray, hop_amp: np.ndarray):
    dim = len(states)
    n_hops = len(hop_src)
    nnz = 0
    for idx in range(dim):
        st = states[idx]
        for h in range(n_hops):
            i = hop_src[h]
            j = hop_dst[h]
            if ((st >> j) & 1) == 1 and ((st >> i) & 1) == 0:
                nnz += 1
    rows = np.empty(nnz, dtype=np.int64)
    cols = np.empty(nnz, dtype=np.int64)
    data = np.empty(nnz, dtype=np.complex128)
    pos = 0
    for idx in range(dim):
        st = states[idx]
        for h in range(n_hops):
            i = hop_src[h]
            j = hop_dst[h]
            if ((st >> j) & 1) == 1 and ((st >> i) & 1) == 0:
                new_st = (st ^ (1 << j)) | (1 << i)
                row_idx = _binary_search(states, new_st)
                sgn = _fermion_sign_between(st, i, j)
                rows[pos] = row_idx
                cols[pos] = idx
                data[pos] = hop_amp[h] * sgn
                pos += 1
    return rows, cols, data


def build_spin_kinetic_csr_complex(states: np.ndarray, T: np.ndarray) -> csr_matrix:
    src_list, dst_list, amp_list = [], [], []
    n_sites = T.shape[0]
    for i in range(n_sites):
        for j in range(n_sites):
            if i != j and abs(T[i, j]) > 1e-14:
                src_list.append(i)
                dst_list.append(j)
                amp_list.append(T[i, j])
    if len(src_list) == 0:
        return csr_matrix((len(states), len(states)), dtype=np.complex128)
    rows, cols, data = _build_spin_hop_coo_complex(
        states,
        np.array(src_list, dtype=np.int64),
        np.array(dst_list, dtype=np.int64),
        np.array(amp_list, dtype=np.complex128),
    )
    return csr_matrix((data, (rows, cols)), shape=(len(states), len(states)))


@njit(parallel=True, cache=True)
def _apply_hubbard_precomp_diag_complex(
    M: np.ndarray, H_diag: np.ndarray,
    up_indptr: np.ndarray, up_indices: np.ndarray, up_data: np.ndarray,
    dn_indptr: np.ndarray, dn_indices: np.ndarray, dn_data: np.ndarray,
) -> np.ndarray:
    d_up, d_dn = M.shape
    out = np.empty((d_up, d_dn), dtype=np.complex128)
    for a in prange(d_up):
        for b in range(d_dn):
            acc = H_diag[a, b] * M[a, b]
            sd = dn_indptr[b]
            ed = dn_indptr[b + 1]
            for ptr in range(sd, ed):
                acc += M[a, dn_indices[ptr]] * dn_data[ptr]
            out[a, b] = acc
        su = up_indptr[a]
        eu = up_indptr[a + 1]
        for ptr in range(su, eu):
            k = up_indices[ptr]
            val = up_data[ptr]
            for b in range(d_dn):
                out[a, b] += val * M[k, b]
    return out


# ---------------------------------------------------------------------------
# Main ExtendedHubbardED class
# ---------------------------------------------------------------------------

class ExtendedHubbardED:
    """
    Exact Diagonalization solver for ExtendedLattice (single-layer / bilayer)
    and Betts10Lattice (C4 tilted 10-site) with exact gauge-invariant
    Transverse Meissner Superfluid Stiffness D_s and Kohn Drude weight D.
    """

    def __init__(self, lattice, n_up: int, n_dn: int,
                 t: float = 1.0, tp: float = 0.0, t_perp: float = 0.0,
                 U: float = 8.0, V: float = 0.0, V_perp: float = 0.0):
        self.lattice = lattice
        self.n_up = int(n_up)
        self.n_dn = int(n_dn)
        self.t = float(t)
        self.tp = float(tp)
        self.t_perp = float(t_perp)
        self.U = float(U)
        self.V = float(V)
        self.V_perp = float(V_perp)

        self.states_up = generate_fock_states(lattice.n_sites, self.n_up)
        self.states_dn = generate_fock_states(lattice.n_sites, self.n_dn)
        self.d_up = len(self.states_up)
        self.d_dn = len(self.states_dn)
        self.dim = self.d_up * self.d_dn

        self.oriented_bonds = lattice.build_oriented_hop_bonds(self.t, self.tp, self.t_perp)
        self.T = lattice.build_hopping_matrix(self.t, self.tp, self.t_perp)
        self.H_up = build_spin_kinetic_csr(self.states_up, self.T)
        self.H_dn = build_spin_kinetic_csr(self.states_dn, self.T) if self.n_dn != self.n_up else self.H_up

        ea = np.array([e[0] for e in lattice.nn_v_edges], dtype=np.int64)
        eb = np.array([e[1] for e in lattice.nn_v_edges], dtype=np.int64)
        v_uu, v_dd, vb0, vb1, vb2, vb3 = _precompute_v_tables(
            self.states_up, self.states_dn, ea, eb, lattice.n_sites
        )

        epa = np.array([e[0] for e in lattice.rung_v_edges], dtype=np.int64)
        epb = np.array([e[1] for e in lattice.rung_v_edges], dtype=np.int64)
        vp_uu, vp_dd, vpb0, _, _, _ = _precompute_v_tables(
            self.states_up, self.states_dn, epa, epb, lattice.n_sites
        )

        self.H_diag = _build_full_diag(
            self.states_up, self.states_dn,
            self.U, self.V, v_uu, v_dd, vb0, vb1, vb2, vb3,
            self.V_perp, vp_uu, vp_dd, vpb0,
        )

        self.E0 = None
        self.evals = None
        self.psi0 = None
        self.degenerate_evecs = []

    def matvec(self, v: np.ndarray) -> np.ndarray:
        M = v.reshape(self.d_up, self.d_dn)
        out = _apply_hubbard_precomp_diag_real(
            M, self.H_diag,
            self.H_up.indptr, self.H_up.indices, self.H_up.data,
            self.H_dn.indptr, self.H_dn.indices, self.H_dn.data,
        )
        return out.ravel()

    def solve(self, k: int = 4, tol: float = 1e-11, seed: int = 42):
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        v0 = rng.standard_normal(self.dim)
        op = LinearOperator((self.dim, self.dim), matvec=self.matvec, dtype=np.float64)
        k_req = min(k, self.dim - 2) if self.dim > 4 else 1
        while True:
            evals, evecs = eigsh(op, k=k_req, which="SA", v0=v0, tol=tol, maxiter=3000)
            order = np.argsort(evals)
            evals = evals[order]
            evecs = evecs[:, order]
            e0 = float(evals[0])
            deg = [evecs[:, j].copy() for j in range(len(evals)) if abs(evals[j] - e0) < 1e-7]
            if len(deg) < k_req or k_req >= min(12, self.dim - 2):
                break
            k_req = min(k_req + 4, self.dim - 2)
        self.evals = evals
        self.E0 = e0
        self.psi0 = evecs[:, 0].reshape(self.d_up, self.d_dn).copy()
        self.degenerate_evecs = deg
        elapsed = time.perf_counter() - t0
        return evals, elapsed

    @staticmethod
    def _resolve_e_vec(alpha):
        if isinstance(alpha, str):
            return {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[alpha]
        ex, ey, ez = float(alpha[0]), float(alpha[1]), float(alpha[2])
        nrm = math.sqrt(ex * ex + ey * ey + ez * ez)
        return (ex / nrm, ey / nrm, ez / nrm)

    def _peierls_bond_factors(self, alpha, q=(0.0, 0.0, 0.0), mode: str = "cos"):
        """
        Exact Peierls bond form-factors g_b for static vector potential
            A(r) = A0 * f(q . r) * e_hat,   f = cos or sin,
        where alpha can be 'x', 'y', 'z', or any 3D unit vector (ex, ey, ez).
        """
        ex, ey, ez = self._resolve_e_vec(alpha)
        qx, qy, qz = float(q[0]), float(q[1]), float(q[2])
        g_list = []
        for (i, j, amp, xi, yi, zi, dx, dy, dz) in self.oriented_bonds:
            e_dot_del = ex * dx + ey * dy + ez * dz
            if abs(e_dot_del) < 1e-15:
                g_list.append(0.0)
                continue
            q_dot_mid = qx * (xi + 0.5 * dx) + qy * (yi + 0.5 * dy) + qz * (zi + 0.5 * dz)
            q_dot_del = qx * dx + qy * dy + qz * dz
            f_val = math.cos(q_dot_mid) if mode == "cos" else math.sin(q_dot_mid)
            g_b = e_dot_del * f_val * _sinc_rad(0.5 * q_dot_del)
            g_list.append(g_b)

        coords = self.lattice.coords
        phases = qx * coords[:, 0] + qy * coords[:, 1] + qz * coords[:, 2]
        if mode == "cos":
            N_w = float(np.sum(np.cos(phases) ** 2))
        else:
            N_w = float(np.sum(np.sin(phases) ** 2))
        return g_list, N_w

    def solve_with_peierls_field(self, alpha="x", q=(0.0, 0.0, 0.0),
                                 A0: float = 0.0, mode: str = "cos",
                                 tol: float = 1e-12, seed: int = 42) -> float:
        g_list, _ = self._peierls_bond_factors(alpha=alpha, q=q, mode=mode)
        N = self.lattice.n_sites
        T_c = np.zeros((N, N), dtype=np.complex128)
        for idx, (i, j, amp, *_rest) in enumerate(self.oriented_bonds):
            phi = A0 * g_list[idx]
            ep = complex(math.cos(phi), math.sin(phi))
            T_c[i, j] += amp * ep
            T_c[j, i] += amp * ep.conjugate()

        H_up_c = build_spin_kinetic_csr_complex(self.states_up, T_c)
        H_dn_c = build_spin_kinetic_csr_complex(self.states_dn, T_c) if self.n_dn != self.n_up else H_up_c

        def mv_c(v):
            M = v.reshape(self.d_up, self.d_dn)
            out = _apply_hubbard_precomp_diag_complex(
                M, self.H_diag,
                H_up_c.indptr, H_up_c.indices, H_up_c.data,
                H_dn_c.indptr, H_dn_c.indices, H_dn_c.data,
            )
            return out.ravel()

        rng = np.random.default_rng(seed)
        v0 = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
        op = LinearOperator((self.dim, self.dim), matvec=mv_c, dtype=np.complex128)
        evals, _ = eigsh(op, k=1, which="SA", v0=v0, tol=tol, maxiter=3000)
        return float(np.real(evals[0]))

    def compute_current_response(self, alpha="x", q=(0.0, 0.0, 0.0),
                                 mode: str = "cos", max_cg: int = 200,
                                 tol_conv: float = 1e-7) -> dict:
        """
        Compute exact static current-current response and stiffness via
        real-arithmetic Projected Conjugate Gradient on A = P_perp (H - E0) P_perp:
            D_resp / pi = (1 / N_w) * [ <K_dia> - 2 * <v | (H - E0)^(-1) | v> ]
        """
        assert self.psi0 is not None, "Call solve() first."
        g_list, N_w = self._peierls_bond_factors(alpha=alpha, q=q, mode=mode)
        if N_w < 1e-12:
            raise ValueError(f"Normalization N_w=0 for q={q}, mode={mode}.")

        N = self.lattice.n_sites
        K_mat = np.zeros((N, N), dtype=np.float64)
        A_mat = np.zeros((N, N), dtype=np.float64)
        for idx, (i, j, amp, *_rest) in enumerate(self.oriented_bonds):
            gb = g_list[idx]
            if abs(gb) < 1e-15:
                continue
            k_amp = (-amp) * gb * gb
            K_mat[i, j] += k_amp
            K_mat[j, i] += k_amp
            a_amp = amp * gb
            A_mat[i, j] += a_amp
            A_mat[j, i] -= a_amp

        K_up = build_spin_kinetic_csr(self.states_up, K_mat)
        K_dn = build_spin_kinetic_csr(self.states_dn, K_mat) if self.n_dn != self.n_up else K_up
        K_psi = _apply_onebody_kronecker_real(
            self.psi0, K_up.indptr, K_up.indices, K_up.data,
            K_dn.indptr, K_dn.indices, K_dn.data
        )
        K_dia_norm = float(np.sum(self.psi0 * K_psi)) / N_w

        A_up = build_spin_kinetic_csr(self.states_up, A_mat)
        A_dn = build_spin_kinetic_csr(self.states_dn, A_mat) if self.n_dn != self.n_up else A_up
        v = _apply_onebody_kronecker_real(
            self.psi0, A_up.indptr, A_up.indices, A_up.data,
            A_dn.indptr, A_dn.indices, A_dn.data
        ).ravel()

        for gs in self.degenerate_evecs:
            v = v - np.dot(gs, v) * gs

        v_norm2 = float(np.dot(v, v))
        if v_norm2 < 1e-28:
            return {
                "K_dia": K_dia_norm,
                "Lambda": 0.0,
                "Lambda_1step": 0.0,
                "D_over_pi": K_dia_norm,
                "D_over_pi_1step": K_dia_norm,
                "v_norm2_over_Nw": 0.0,
                "cg_steps": 0,
                "rel_res": 0.0,
            }

        max_iter = min(max_cg, self.dim)
        w_vec = np.zeros_like(v)
        r_vec = v.copy()
        p_vec = r_vec.copy()
        rs_old = v_norm2
        v_norm = math.sqrt(v_norm2)
        res_1step = 0.0
        n_iters = 0
        rel_res = 1.0

        for it in range(max_iter):
            Ap = self.matvec(p_vec) - self.E0 * p_vec
            for gs in self.degenerate_evecs:
                Ap -= np.dot(gs, Ap) * gs
            pAp = float(np.dot(p_vec, Ap))
            if pAp <= 1e-28:
                break
            alpha_cg = rs_old / pAp
            w_vec += alpha_cg * p_vec
            r_vec -= alpha_cg * Ap
            for gs in self.degenerate_evecs:
                r_vec -= np.dot(gs, r_vec) * gs
            n_iters = it + 1
            if it == 0:
                res_1step = float(np.dot(v, w_vec))
            rs_new = float(np.dot(r_vec, r_vec))
            rel_res = math.sqrt(max(0.0, rs_new)) / v_norm
            if rel_res < tol_conv:
                break
            beta_cg = rs_new / rs_old
            p_vec = r_vec + beta_cg * p_vec
            rs_old = rs_new

        res_val = float(np.dot(v, w_vec))
        Lambda_exact = 2.0 * res_val / N_w
        Lambda_1step = 2.0 * res_1step / N_w
        return {
            "K_dia": K_dia_norm,
            "Lambda": Lambda_exact,
            "Lambda_1step": Lambda_1step,
            "D_over_pi": K_dia_norm - Lambda_exact,
            "D_over_pi_1step": K_dia_norm - Lambda_1step,
            "v_norm2_over_Nw": v_norm2 / N_w,
            "cg_steps": n_iters,
            "rel_res": rel_res,
        }

    def pair_bond_corr(self, i: int, ip: int, j: int, jp: int) -> float:
        M = self.psi0
        t1 = _compute_two_body_up_dn(M, self.states_up, self.states_dn, i, j, ip, jp)
        t2 = _compute_two_body_up_dn(M, self.states_up, self.states_dn, i, jp, ip, j)
        t3 = _compute_two_body_up_dn(M, self.states_up, self.states_dn, ip, j, i, jp)
        t4 = _compute_two_body_up_dn(M, self.states_up, self.states_dn, ip, jp, i, j)
        return 0.5 * (t1 + t2 + t3 + t4)

    def compute_all_observables(self, compute_pairing: bool = True) -> dict:
        assert self.psi0 is not None, "Call solve() first."
        M = self.psi0
        N = self.lattice.n_sites
        n_up_s, n_dn_s, docc_s, nn_corr, szsz_corr = _compute_diag_observables(
            M, self.states_up, self.states_dn, N
        )
        double_occ_total = float(np.sum(docc_s))
        E_U = self.U * double_occ_total
        E_V = self.V * sum(float(nn_corr[a, b]) for (a, b) in self.lattice.nn_v_edges)
        E_Vp = self.V_perp * sum(float(nn_corr[a, b]) for (a, b) in self.lattice.rung_v_edges)
        E_kin = self.E0 - E_U - E_V - E_Vp

        sxy = _compute_s_plus_s_minus_matrix(M, self.states_up, self.states_dn, N)
        for i in range(N):
            sxy[i, i] = 0.5 * (n_up_s[i] + n_dn_s[i] - 2.0 * docc_s[i])
        ss_corr = szsz_corr + sxy

        n_avg = (self.n_up + self.n_dn) / N
        dn_dn = nn_corr - n_avg * (n_up_s[:, None] + n_dn_s[:, None] + n_up_s[None, :] + n_dn_s[None, :]) + n_avg * n_avg
        rx = self.lattice.coords[:, 0]
        ry = self.lattice.coords[:, 1]
        rz = self.lattice.coords[:, 2]

        q_pts = self.lattice.momentum_points()
        S_list = []
        N_list = []
        S_pi_list = []
        q_norms = []
        for qx, qy in q_pts:
            ph0 = np.exp(1j * (qx * rx + qy * ry))
            S_list.append(float(np.real(ph0.conj() @ ss_corr @ ph0) / N))
            N_list.append(float(np.real(ph0.conj() @ dn_dn @ ph0) / N))
            q_norms.append(math.hypot(qx, qy))
            if self.lattice.n_layers == 2:
                ph_pi = ph0 * np.where(rz == 0, 1.0, -1.0)
                S_pi_list.append(float(np.real(ph_pi.conj() @ ss_corr @ ph_pi) / N))

        nonzero_idx = [i for i, qn in enumerate(q_norms) if qn > 1e-8]
        min_qn = min(q_norms[i] for i in nonzero_idx) if nonzero_idx else 0.0
        n_qmin_vals = [N_list[i] for i in nonzero_idx if abs(q_norms[i] - min_qn) < 1e-6]

        res = {
            "E_total": self.E0,
            "E_per_site": self.E0 / N,
            "E_kin_per_site": E_kin / N,
            "E_U_per_site": E_U / N,
            "E_V_per_site": E_V / N,
            "double_occ": double_occ_total / N,
            "S_total_sq": float(np.sum(ss_corr)),
            "gap_E1_E0": float(self.evals[1] - self.evals[0]) if len(self.evals) > 1 else None,
            "S_q_max": float(max(S_list)),
            "N_q_max": float(max(N_list[i] for i in nonzero_idx)) if nonzero_idx else 0.0,
            "N_q_min": float(np.mean(n_qmin_vals)) if n_qmin_vals else 0.0,
            "q_pts": q_pts,
            "S_q0": S_list,
            "N_q0": N_list,
        }

        if self.lattice.n_layers == 2:
            res["S_qpi_max"] = float(max(S_pi_list))
            rung_ss = [float(ss_corr[i0, i1]) for (i0, i1, _) in self.lattice.rung_bonds]
            rung_nn = [float(nn_corr[i0, i1]) for (i0, i1, _) in self.lattice.rung_bonds]
            res["rung_S_dot_S"] = float(np.mean(rung_ss))
            res["rung_n_n"] = float(np.mean(rung_nn))

        if compute_pairing:
            bonds = [(a, b) for (a, b, _) in self.lattice.nn_bonds]
            bond_idx = {}
            for idx, (a, b) in enumerate(bonds):
                bond_idx[(a, b)] = idx
                bond_idx[(b, a)] = idx
            n_b = len(bonds)
            Phi_bond = np.zeros((n_b, n_b), dtype=np.float64)
            for u in range(n_b):
                i, ip = bonds[u]
                for v in range(u, n_b):
                    j, jp = bonds[v]
                    val = self.pair_bond_corr(i, ip, j, jp)
                    Phi_bond[u, v] = val
                    Phi_bond[v, u] = val

            P_d_mat = np.zeros((N, N), dtype=np.float64)
            for i in range(N):
                for j in range(N):
                    acc = 0.0
                    for ni, si in self.lattice.site_dwave[i]:
                        bi = bond_idx[(i, ni)]
                        for nj, sj in self.lattice.site_dwave[j]:
                            bj = bond_idx[(j, nj)]
                            acc += si * sj * Phi_bond[bi, bj]
                    P_d_mat[i, j] = 0.25 * acc

            dd_pd = {}
            for i in range(N):
                for j in range(N):
                    if self.lattice.coords[i, 2] == self.lattice.coords[j, 2]:
                        r = round(math.sqrt(self.lattice.dist_sq_2d[i, j]), 4)
                        dd_pd.setdefault(r, []).append(P_d_mat[i, j])
            res["P_d_by_r"] = {str(r): float(np.mean(v)) for r, v in sorted(dd_pd.items())}

            dd_xy = {}
            for ia, ipa, pha in self.lattice.x_bonds:
                ba = bond_idx[(ia, ipa)]
                for ib, ipb, phb in self.lattice.y_bonds:
                    if self.lattice.coords[ia, 2] == self.lattice.coords[ib, 2]:
                        bb = bond_idx[(ib, ipb)]
                        r = round(math.sqrt(self.lattice.dist_sq_2d[ia, ib]), 4)
                        dd_xy.setdefault(r, []).append(pha * phb * Phi_bond[ba, bb])
            res["Phi_xy_by_r"] = {str(r): float(np.mean(v)) for r, v in sorted(dd_xy.items())}

            if self.lattice.n_layers == 2:
                rungs = self.lattice.rung_bonds
                n_r = len(rungs)
                dd_perp = {}
                for u in range(n_r):
                    i0, i1, _ = rungs[u]
                    for v in range(u, n_r):
                        j0, j1, _ = rungs[v]
                        val = self.pair_bond_corr(i0, i1, j0, j1)
                        r = round(math.sqrt(self.lattice.dist_sq_2d[i0, j0]), 4)
                        dd_perp.setdefault(r, []).append(val)
                        if u != v:
                            dd_perp[r].append(val)
                res["P_perp_by_r"] = {str(r): float(np.mean(v)) for r, v in sorted(dd_perp.items())}

        return res


def compute_pair_binding_and_charge_gap(lattice, n_e: int,
                                        t: float = 1.0, tp: float = 0.0, t_perp: float = 0.0,
                                        U: float = 8.0, V: float = 0.0, V_perp: float = 0.0,
                                        E_ne: float = None):
    """
    Exact Cooper Pair Binding Energy & Charge Gap around even N_e:
      Delta_pair(N_e) = E(N_e) + E(N_e - 2) - 2 * E(N_e - 1)   (< 0 => bound Cooper pair!)
      Delta_c2(N_e)   = E(N_e + 2) + E(N_e - 2) - 2 * E(N_e)   (< 0 => Phase Separation!)
    """
    assert n_e % 2 == 0
    nu = n_e // 2
    if E_ne is None:
        ed0 = ExtendedHubbardED(lattice, nu, nu, t=t, tp=tp, t_perp=t_perp, U=U, V=V, V_perp=V_perp)
        ev0, _ = ed0.solve(k=1)
        E_ne = float(ev0[0])

    ed_m1 = ExtendedHubbardED(lattice, nu, nu - 1, t=t, tp=tp, t_perp=t_perp, U=U, V=V, V_perp=V_perp)
    ev_m1, _ = ed_m1.solve(k=1)
    E_m1 = float(ev_m1[0])

    ed_m2 = ExtendedHubbardED(lattice, nu - 1, nu - 1, t=t, tp=tp, t_perp=t_perp, U=U, V=V, V_perp=V_perp)
    ev_m2, _ = ed_m2.solve(k=1)
    E_m2 = float(ev_m2[0])

    E_p2 = None
    delta_c2 = None
    if nu + 1 <= lattice.n_sites:
        ed_p2 = ExtendedHubbardED(lattice, nu + 1, nu + 1, t=t, tp=tp, t_perp=t_perp, U=U, V=V, V_perp=V_perp)
        ev_p2, _ = ed_p2.solve(k=1)
        E_p2 = float(ev_p2[0])
        delta_c2 = float(E_p2 + E_m2 - 2.0 * E_ne)

    delta_pair = float(E_ne + E_m2 - 2.0 * E_m1)
    return {
        "E_ne": float(E_ne),
        "E_ne_m1": E_m1,
        "E_ne_m2": E_m2,
        "E_ne_p2": E_p2,
        "Delta_pair": delta_pair,
        "Delta_c2": delta_c2,
    }
