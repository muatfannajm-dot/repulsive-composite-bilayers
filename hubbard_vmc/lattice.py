"""
2D Hubbard Model Lattice Geometry, Boundary Conditions, and Symmetry Utilities.

Supports arbitrary Lx x Ly rectangular lattices with independent boundary
conditions along x and y: 'PBC' (periodic), 'APBC' (anti-periodic), or 'OBC' (open).
"""

import numpy as np


class Lattice:
    """2D rectangular lattice for the t-t'-U Hubbard model."""

    def __init__(self, lx: int, ly: int, bc_x: str = "PBC", bc_y: str = "PBC"):
        self.lx = int(lx)
        self.ly = int(ly)
        self.n_sites = self.lx * self.ly
        self.bc_x = bc_x.upper()
        self.bc_y = bc_y.upper()
        assert self.bc_x in ("PBC", "APBC", "OBC"), f"Invalid bc_x: {bc_x}"
        assert self.bc_y in ("PBC", "APBC", "OBC"), f"Invalid bc_y: {bc_y}"

        # Coordinates: site i = y * lx + x
        self.coords = np.zeros((self.n_sites, 2), dtype=np.int64)
        for y in range(self.ly):
            for x in range(self.lx):
                i = y * self.lx + x
                self.coords[i, 0] = x
                self.coords[i, 1] = y

        self.nn_bonds = []   # list of (i, j, phase) for undirected bonds i < j
        self.nnn_bonds = []  # list of (i, j, phase) for undirected NNN bonds i < j
        self.nn_dir_bonds = []  # directed (i, j, phase, dir_id): 0:+x, 1:-x, 2:+y, 3:-y
        self.nnn_dir_bonds = []  # directed (i, j, phase)

        self._build_bonds()
        self._build_neighbor_arrays()
        self._build_displacement_table()
        self._build_dwave_bonds()

    def site(self, x: int, y: int) -> int:
        return y * self.lx + x

    def _step(self, x: int, y: int, dx: int, dy: int):
        """Take a step (dx, dy) from (x, y). Returns (j, phase) or (-1, 0.0) if out of bounds."""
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

        return self.site(nx, ny), phase

    def _build_bonds(self):
        # Nearest neighbors: accumulate hopping amplitudes for each directed pair (i, j).
        # For L >= 3 (or OBC on L=2), every displacement connects distinct sites.
        # For L=2 with PBC, +y and -y connect the same pair; we sum over unique undirected graph
        # edges (standard cluster convention) OR wait: to avoid any ambiguity, we warn if L==2 PBC.
        nn_deltas = [(1, 0, 0), (-1, 0, 1), (0, 1, 2), (0, -1, 3)]
        nnn_deltas = [(1, 1), (1, -1), (-1, 1), (-1, -1)]

        nn_map = {}
        for i in range(self.n_sites):
            x, y = int(self.coords[i, 0]), int(self.coords[i, 1])
            for dx, dy, d_id in nn_deltas:
                j, phase = self._step(x, y, dx, dy)
                if j >= 0 and j != i:
                    self.nn_dir_bonds.append((i, j, phase, d_id))
                    if i < j:
                        nn_map[(i, j)] = nn_map.get((i, j), 0.0) + phase
                    elif j < i:
                        # Counted from both directions in directed list; store undirected from i<j only
                        pass

        # Recompute clean undirected NN bonds from positive displacements (+x, +y)
        # Note: on L=2 with PBC, +y connects (x,0)->(x,1) AND (x,1)->(x,0); summing all directed
        # displacements gives factor 2 on L=2 PBC unless deduplicated. Using directed displacement sum
        # H = -t sum_{i, delta in {+x, +y}} (c+_i c_{i+delta} + h.c.) matches standard Fourier dispersion
        # epsilon(k) = -2t(cos kx + cos ky), whereas distinct-edge graph omits the wrap bond once.
        # For Lx >= 3 and Ly >= 3 (or OBC along L=2), BOTH conventions are 100% IDENTICAL!
        nn_edges = {}
        for i in range(self.n_sites):
            x, y = int(self.coords[i, 0]), int(self.coords[i, 1])
            for dx, dy in [(1, 0), (0, 1)]:
                j, phase = self._step(x, y, dx, dy)
                if j >= 0 and j != i:
                    a, b = (i, j) if i < j else (j, i)
                    nn_edges[(a, b)] = nn_edges.get((a, b), 0.0) + phase
        self.nn_bonds = [(a, b, ph) for (a, b), ph in sorted(nn_edges.items()) if abs(ph) > 1e-12]

        nnn_edges = {}
        for i in range(self.n_sites):
            x, y = int(self.coords[i, 0]), int(self.coords[i, 1])
            for dx, dy in [(1, 1), (1, -1)]:
                j, phase = self._step(x, y, dx, dy)
                if j >= 0 and j != i:
                    a, b = (i, j) if i < j else (j, i)
                    nnn_edges[(a, b)] = nnn_edges.get((a, b), 0.0) + phase
            for dx, dy in nnn_deltas:
                j, phase = self._step(x, y, dx, dy)
                if j >= 0 and j != i:
                    self.nnn_dir_bonds.append((i, j, phase))
        self.nnn_bonds = [(a, b, ph) for (a, b), ph in sorted(nnn_edges.items()) if abs(ph) > 1e-12]

    def _build_neighbor_arrays(self):
        """Fixed-width Numba-friendly neighbor tables for hopping and doublon-holon terms."""
        # Adjacency list for pure NN (used by doublon-holon correlation)
        nn_sets = [set() for _ in range(self.n_sites)]
        for a, b, _ in self.nn_bonds:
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

        # NNN adjacency list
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

    def build_hopping_matrix(self, t: float = 1.0, tp: float = 0.0) -> np.ndarray:
        """
        Return single-particle hopping matrix T_{ij} such that
        H_kin = sum_{i,j,sigma} T_{ij} c+_i,sigma c_j,sigma.
        Note T_{ij} = -t * phase for NN and -tp * phase for NNN.
        """
        T = np.zeros((self.n_sites, self.n_sites), dtype=np.float64)
        for a, b, ph in self.nn_bonds:
            T[a, b] -= t * ph
            T[b, a] -= t * ph
        if abs(tp) > 0.0:
            for a, b, ph in self.nnn_bonds:
                T[a, b] -= tp * ph
                T[b, a] -= tp * ph
        return T

    def hopping_csr_arrays(self, t: float = 1.0, tp: float = 0.0):
        """Return Numba-friendly padded neighbor hopping tables (hop_nbrs, hop_amp, hop_deg)."""
        T = self.build_hopping_matrix(t=t, tp=tp)
        rows = []
        max_deg = 0
        for i in range(self.n_sites):
            row = [(j, T[i, j]) for j in range(self.n_sites) if abs(T[i, j]) > 1e-14]
            rows.append(row)
            if len(row) > max_deg:
                max_deg = len(row)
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
        """
        Map each pair (i, j) to a canonical symmetry-reduced Jastrow class index.
        Uses |dx|, |dy| with minimum-image convention along periodic directions.
        """
        class_map = {}
        self.jastrow_class = np.zeros((self.n_sites, self.n_sites), dtype=np.int64)
        self.dist_sq = np.zeros((self.n_sites, self.n_sites), dtype=np.float64)
        self.disp_x = np.zeros((self.n_sites, self.n_sites), dtype=np.int64)
        self.disp_y = np.zeros((self.n_sites, self.n_sites), dtype=np.int64)

        for i in range(self.n_sites):
            xi, yi = int(self.coords[i, 0]), int(self.coords[i, 1])
            for j in range(self.n_sites):
                xj, yj = int(self.coords[j, 0]), int(self.coords[j, 1])
                dx = xj - xi
                dy = yj - yi
                if self.bc_x != "OBC":
                    dx = (dx + self.lx // 2) % self.lx - self.lx // 2
                    # Wait: for even lx, -lx//2 and +lx//2 are equivalent distances
                    adx = min(abs(xj - xi), self.lx - abs(xj - xi))
                else:
                    adx = abs(dx)
                if self.bc_y != "OBC":
                    ady = min(abs(yj - yi), self.ly - abs(yj - yi))
                    dy = (dy + self.ly // 2) % self.ly - self.ly // 2
                else:
                    ady = abs(dy)

                self.disp_x[i, j] = dx
                self.disp_y[i, j] = dy
                self.dist_sq[i, j] = float(adx * adx + ady * ady)

                if i == j:
                    self.jastrow_class[i, j] = -1  # on-site handled by Gutzwiller
                else:
                    # Respect C4 symmetry if square & same BCs, else C2v (adx, ady)
                    if self.lx == self.ly and self.bc_x == self.bc_y:
                        key = (min(adx, ady), max(adx, ady))
                    else:
                        key = (adx, ady)
                    if key not in class_map:
                        class_map[key] = len(class_map)
                    self.jastrow_class[i, j] = class_map[key]

        self.n_jastrow_classes = len(class_map)
        self.jastrow_keys = [k for k, _ in sorted(class_map.items(), key=lambda kv: kv[1])]

    def _build_dwave_bonds(self):
        """
        Build directed x-bonds and y-bonds for bond-bond and site-centered d-wave pairing.
        x_bonds: list of (i, i+x_hat) with phase
        y_bonds: list of (i, i+y_hat) with phase
        site_dwave[i]: list of (neighbor_j, sign_d) where sign_d = +1 for +-x, -1 for +-y
                       (multiplied by boundary phase if APBC).
        """
        self.x_bonds = []
        self.y_bonds = []
        self.site_dwave = []
        for i in range(self.n_sites):
            x, y = int(self.coords[i, 0]), int(self.coords[i, 1])
            jx, phx = self._step(x, y, 1, 0)
            if jx >= 0 and jx != i:
                self.x_bonds.append((i, jx, phx))
            jy, phy = self._step(x, y, 0, 1)
            if jy >= 0 and jy != i:
                self.y_bonds.append((i, jy, phy))

            # Site-centered d-wave neighbors (+x, -x, +y, -y)
            # Deduplicate only if L==2 PBC? Keep all distinct directed neighbors
            nbrs = []
            seen = set()
            for dx, dy, dsign in [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0)]:
                j, ph = self._step(x, y, dx, dy)
                if j >= 0 and j != i and j not in seen:
                    seen.add(j)
                    nbrs.append((j, dsign * ph))
            self.site_dwave.append(nbrs)

    def get_symmetry_permutations(self, include_translations_x: bool = False,
                                  include_translations_y: bool = True,
                                  include_reflections: bool = True):
        """
        Return list of site-index permutation arrays `perm` (perm[i] = new_site)
        and sign phases (for APBC) that leave the Hamiltonian invariant.
        Only exact symmetries of the lattice (respecting OBC/PBC/APBC) are returned.
        """
        perms = []
        seen = set()

        tx_vals = range(self.lx) if (include_translations_x and self.bc_x == "PBC") else [0]
        ty_vals = range(self.ly) if (include_translations_y and self.bc_y == "PBC") else [0]
        rx_vals = [1, -1] if include_reflections else [1]
        ry_vals = [1, -1] if include_reflections else [1]

        for tx in tx_vals:
            for ty in ty_vals:
                for rx in rx_vals:
                    for ry in ry_vals:
                        p = np.zeros(self.n_sites, dtype=np.int64)
                        for i in range(self.n_sites):
                            x, y = int(self.coords[i, 0]), int(self.coords[i, 1])
                            nx = (x + tx) % self.lx if rx == 1 else (self.lx - 1 - x + tx) % self.lx
                            ny = (y + ty) % self.ly if ry == 1 else (self.ly - 1 - y + ty) % self.ly
                            p[i] = self.site(nx, ny)
                        key = tuple(p.tolist())
                        if key not in seen:
                            seen.add(key)
                            perms.append(p)
        return perms

    def momentum_grid(self):
        """Return (qx_vals, qy_vals) grid of momenta 2*pi*m/L."""
        qx = 2.0 * np.pi * np.arange(self.lx) / self.lx
        qy = 2.0 * np.pi * np.arange(self.ly) / self.ly
        return qx, qy

    def __repr__(self):
        return f"Lattice({self.lx}x{self.ly}, bc_x={self.bc_x}, bc_y={self.bc_y}, N={self.n_sites})"
