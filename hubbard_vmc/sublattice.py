"""
Exact Group-Orbit Sublattice Parameter Tying for the AGP Pairing Matrix F_{ij}.

Following Tahara & Imada (JPSJ 2008) and Misawa et al. (CPC 2019, mVMC), reducing
the pairing matrix F_{ij} to physically exact sublattice orbits cuts the SR parameter
count by 4x-32x without sacrificing stripe or d-wave superconductivity expressivity,
dramatically lowering Fisher-matrix sampling variance (P / N_s << 1).
"""

import numpy as np
from lattice import Lattice


def build_orbit_tying(n_sites: int, generators: list) -> tuple[np.ndarray, int]:
    """
    Partition all N x N pairs (i, j) into equivalence classes (orbits) under a list
    of symmetry generators `gen(i, j) -> (i', j')`.
    Returns:
        F_map: (N, N) int64 array mapping (i, j) -> orbit_id in [0, n_orbits)
        n_orbits: int number of independent variational parameters
    """
    F_map = np.full((n_sites, n_sites), -1, dtype=np.int64)
    orbit_id = 0
    for i0 in range(n_sites):
        for j0 in range(n_sites):
            if F_map[i0, j0] != -1:
                continue
            # BFS over the orbit of (i0, j0)
            stack = [(i0, j0)]
            F_map[i0, j0] = orbit_id
            while stack:
                ci, cj = stack.pop()
                for gen in generators:
                    ni, nj = gen(ci, cj)
                    if F_map[ni, nj] == -1:
                        F_map[ni, nj] = orbit_id
                        stack.append((ni, nj))
            orbit_id += 1
    return F_map, orbit_id


def make_y_stripe_afm_tying(lat: Lattice) -> tuple[np.ndarray, int]:
    """
    Exact vertical-stripe + Neel-along-y sublattice symmetry:
      Generator 1: T_y o S_flip: (x1, y1; x2, y2) -> (x2, (y2+1)%Ly; x1, (y1+1)%Ly)
    Allows:
      - Arbitrary x-dependent vertical stripes (period-4, period-8, open cylinder edges)
      - Neel AFM spin order along y (period-2 along y with spin flip on shift +1)
      - Uniform, modulated, or anti-phase (PDW) d-wave singlet pairing!
    On 4x8: reduces F from 1024 -> 256 parameters (4x reduction).
    """
    assert lat.bc_y == "PBC", "y-translation requires PBC along y"

    def gen_ty_sflip(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        ni = lat.site(x2, (y2 + 1) % lat.ly)
        nj = lat.site(x1, (y1 + 1) % lat.ly)
        return ni, nj

    return build_orbit_tying(lat.n_sites, [gen_ty_sflip])


def make_y_stripe_afm_ry_tying(lat: Lattice) -> tuple[np.ndarray, int]:
    """
    Vertical-stripe + Neel-along-y + y-reflection symmetry:
      Gen 1: T_y o S_flip
      Gen 2: R_y (y -> (-y) % Ly, preserves sublattice parity (-1)^(x+y)!)
    On 4x8: reduces F from 1024 -> ~160 parameters (6.4x reduction), preserving
    full arbitrary x-stripe + Neel AFM + d-wave SC freedom.
    """
    assert lat.bc_y == "PBC"

    def gen_ty_sflip(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x2, (y2 + 1) % lat.ly), lat.site(x1, (y1 + 1) % lat.ly)

    def gen_ry(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x1, (-y1) % lat.ly), lat.site(x2, (-y2) % lat.ly)

    return build_orbit_tying(lat.n_sites, [gen_ty_sflip, gen_ry])


def make_p4_stripe_tying(lat: Lattice, pi_phase_shift: bool = True) -> tuple[np.ndarray, int]:
    """
    Period-4 vertical stripe sublattice on PBC lattice (Lx divisible by 4):
      Gen 1: T_y o S_flip
      Gen 2: R_y (y -> (-y) % Ly)
      Gen 3: T_x^4 o S_flip (if pi_phase_shift=True, captures AFM pi-phase shift across stripe)
             or T_x^4 (if pi_phase_shift=False)
    On 4x8 PBC: reduces F from 1024 -> ~80 parameters (~13x reduction!).
    """
    assert lat.bc_x == "PBC" and lat.bc_y == "PBC" and lat.lx % 4 == 0

    def gen_ty_sflip(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x2, (y2 + 1) % lat.ly), lat.site(x1, (y1 + 1) % lat.ly)

    def gen_ry(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x1, (-y1) % lat.ly), lat.site(x2, (-y2) % lat.ly)

    def gen_tx4(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        if pi_phase_shift:
            return lat.site((x2 + 4) % lat.lx, y2), lat.site((x1 + 4) % lat.lx, y1)
        return lat.site((x1 + 4) % lat.lx, y1), lat.site((x2 + 4) % lat.lx, y2)

    return build_orbit_tying(lat.n_sites, [gen_ty_sflip, gen_ry, gen_tx4])


def make_uniform_2sub_tying(lat: Lattice) -> tuple[np.ndarray, int]:
    """
    2-site checkerboard sublattice (uniform d-wave BCS + Neel AFM):
      Gen 1: T_x o S_flip
      Gen 2: T_y o S_flip
    On 4x8 PBC: reduces F from 1024 -> 32 parameters (32x reduction!).
    """
    assert lat.bc_x == "PBC" and lat.bc_y == "PBC"

    def gen_tx_sflip(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site((x2 + 1) % lat.lx, y2), lat.site((x1 + 1) % lat.lx, y1)

    def gen_ty_sflip(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x2, (y2 + 1) % lat.ly), lat.site(x1, (y1 + 1) % lat.ly)

    return build_orbit_tying(lat.n_sites, [gen_tx_sflip, gen_ty_sflip])


def project_F_onto_tying(F: np.ndarray, F_map: np.ndarray, n_orbits: int, F_sign: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Average an initial N x N pairing matrix F over each orbit in F_map
    (respecting optional sign array F_sign in {+1, -1} so F[i,j] = F_sign[i,j] * params[F_map[i,j]]).
    Returns (F_projected, orbit_params).
    """
    N = F.shape[0]
    sums = np.zeros(n_orbits, dtype=np.float64)
    cnts = np.zeros(n_orbits, dtype=np.int64)
    for i in range(N):
        for j in range(N):
            oid = F_map[i, j]
            if oid < 0:
                continue
            sgn = 1.0 if F_sign is None else float(F_sign[i, j])
            sums[oid] += sgn * F[i, j]
            cnts[oid] += 1
    params = sums / np.maximum(cnts, 1)
    F_proj = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(N):
            oid = F_map[i, j]
            if oid >= 0:
                sgn = 1.0 if F_sign is None else float(F_sign[i, j])
                F_proj[i, j] = sgn * params[oid]
    return F_proj, params


def build_signed_orbit_tying(n_sites: int, signed_generators: list) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Partition all N x N pairs (i, j) into signed equivalence classes under generators
    `gen(i, j) -> (i', j', sign)` where sign in {+1, -1} means F[i', j'] = sign * F[i, j].
    Orbits that map onto themselves with sign = -1 are identically zero (orbit_id = -1, sign = 0.0).
    Returns:
        F_map: (N, N) int64 array (-1 for identically-zero entries, else 0..n_orbits-1)
        F_sign: (N, N) float64 array in {-1.0, 0.0, +1.0}
        n_orbits: number of independent non-zero parameters
    """
    visited = np.zeros((n_sites, n_sites), dtype=np.bool_)
    F_map = np.full((n_sites, n_sites), -1, dtype=np.int64)
    F_sign = np.zeros((n_sites, n_sites), dtype=np.float64)
    orbit_id = 0

    for i0 in range(n_sites):
        for j0 in range(n_sites):
            if visited[i0, j0]:
                continue
            # BFS over the orbit tracking relative sign to (i0, j0)
            local_sign = {(i0, j0): 1}
            stack = [(i0, j0)]
            visited[i0, j0] = True
            frustrated = False
            while stack:
                ci, cj = stack.pop()
                cs = local_sign[(ci, cj)]
                for gen in signed_generators:
                    ni, nj, gs = gen(ci, cj)
                    ns = cs * gs
                    if (ni, nj) not in local_sign:
                        local_sign[(ni, nj)] = ns
                        visited[ni, nj] = True
                        stack.append((ni, nj))
                    elif local_sign[(ni, nj)] != ns:
                        frustrated = True
            if not frustrated:
                for (ci, cj), cs in local_sign.items():
                    F_map[ci, cj] = orbit_id
                    F_sign[ci, cj] = float(cs)
                orbit_id += 1

    return F_map, F_sign, orbit_id


def make_p4_stripe_pdw_tying(lat: Lattice) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Exact anti-phase PDW + pi-phase-shifted AFM period-4 vertical stripe sublattice:
      Gen 1: T_y o S_flip: F(x1, y1; x2, y2) -> +F(x2, y2+1; x1, y1+1)
      Gen 2: R_y:          F(x1, y1; x2, y2) -> +F(x1, -y1; x2, -y2)
      Gen 3: T_x^4 (odd!): F(x1, y1; x2, y2) -> -F(x1+4, y1; x2+4, y2)
    Notice Gen 3 flips BOTH the symmetric singlet pairing F^{(S)} -> -F^{(S)} (anti-phase PDW!)
    AND the antisymmetric AFM triplet F^{(A)} -> -F^{(A)} (pi-phase-shifted AFM!),
    with NO spin-flip conflict! For even N_p (e.g. N_p=14 on 4x8), Pf(-X) = (-1)^{N_p} Pf(X) = +Pf(X).
    """
    assert lat.bc_x == "PBC" and lat.bc_y == "PBC" and lat.lx % 4 == 0

    def gen_ty_sflip(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x2, (y2 + 1) % lat.ly), lat.site(x1, (y1 + 1) % lat.ly), 1

    def gen_ry(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x1, (-y1) % lat.ly), lat.site(x2, (-y2) % lat.ly), 1

    def gen_tx4_odd(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site((x1 + 4) % lat.lx, y1), lat.site((x2 + 4) % lat.lx, y2), -1

    return build_signed_orbit_tying(lat.n_sites, [gen_ty_sflip, gen_ry, gen_tx4_odd])


def make_2x2_sublattice_tying(lat: Lattice) -> tuple[np.ndarray, int]:
    """
    2x2 supercell (4-site unit cell) sublattice tying for isotropic 2D lattices (e.g. 6x6 PBC):
      Gen 1: T_x^2: (x1+2, y1; x2+2, y2)
      Gen 2: T_y^2: (x1, y1+2; x2, y2+2)
      Gen 3: T_x o T_y: (x1+1, y1+1; x2+1, y2+1)  [preserves checkerboard sublattice!]
    Allows uniform d-wave SC, Neel AFM, and short-range dimer/plaquette correlations.
    On 6x6 PBC: reduces F from 1296 -> 72 parameters (18x reduction!).
    """
    assert lat.bc_x == "PBC" and lat.bc_y == "PBC" and lat.lx % 2 == 0 and lat.ly % 2 == 0

    def gen_tx2(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site((x1 + 2) % lat.lx, y1), lat.site((x2 + 2) % lat.lx, y2)

    def gen_ty2(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x1, (y1 + 2) % lat.ly), lat.site(x2, (y2 + 2) % lat.ly)

    def gen_diag(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site((x1 + 1) % lat.lx, (y1 + 1) % lat.ly), lat.site((x2 + 1) % lat.lx, (y2 + 1) % lat.ly)

    return build_orbit_tying(lat.n_sites, [gen_tx2, gen_ty2, gen_diag])


def make_p3_stripe_tying(lat: Lattice, pi_phase_shift: bool = True) -> tuple[np.ndarray, int]:
    """
    Period-3 vertical stripe sublattice on 6x6 PBC (Lx divisible by 6):
      Gen 1: T_y o S_flip
      Gen 2: R_y
      Gen 3: T_x^3 o S_flip (if pi_phase_shift=True -> lambda_c=3, lambda_s=6, unfrustrated on Lx=6!)
    On 6x6 PBC: reduces F from 1296 -> ~108 parameters!
    """
    assert lat.bc_x == "PBC" and lat.bc_y == "PBC" and lat.lx % 6 == 0

    def gen_ty_sflip(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x2, (y2 + 1) % lat.ly), lat.site(x1, (y1 + 1) % lat.ly)

    def gen_ry(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x1, (-y1) % lat.ly), lat.site(x2, (-y2) % lat.ly)

    def gen_tx3(i: int, j: int):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        if pi_phase_shift:
            return lat.site((x2 + 3) % lat.lx, y2), lat.site((x1 + 3) % lat.lx, y1)
        return lat.site((x1 + 3) % lat.lx, y1), lat.site((x2 + 3) % lat.lx, y2)

    return build_orbit_tying(lat.n_sites, [gen_ty_sflip, gen_ry, gen_tx3])


if __name__ == "__main__":
    lat = Lattice(8, 4, bc_x="PBC", bc_y="PBC")
    for name, fn in [
        ("y_stripe_afm", make_y_stripe_afm_tying),
        ("y_stripe_afm_ry", make_y_stripe_afm_ry_tying),
        ("p4_stripe_pi", make_p4_stripe_tying),
        ("uniform_2sub", make_uniform_2sub_tying),
    ]:
        fmap, n_orb = fn(lat)
        print(f"{name:18s}: {n_orb:4d} independent F parameters (down from {lat.n_sites**2})")
