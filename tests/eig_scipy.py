#!/usr/bin/env python3
"""Stage 3 independent check: build the two-group matrices M and F of a tiny
bare box explicitly with scipy.sparse, find the largest eigenvalue of M^-1 F,
and compare it with the solver's k. Usage: eig_scipy.py path/to/diff"""
import subprocess
import sys

try:
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
except ImportError:
    print("SKIP scipy eigensolver: numpy/scipy not importable here "
          "(on the cluster: module load SciPy-bundle/2023.07-gfbf-2023a)")
    sys.exit(0)

# Same illustrative two-group data as tests/test_box.c (not a real reactor).
D = [1.5, 0.4]
SIG_R = [0.010 + 0.020, 0.080]
NUSIG_F = [0.005, 0.135]
CHI = [1.0, 0.0]
SIG_S = [[0.0, 0.020], [0.0, 0.0]]      # [from][to]
TOL = 1e-10


def matrices(lx, ly, lz, nx, ny, nz):
    """M (loss) and F (production) for zero flux on every face, cell-centred.
    A boundary face sees a ghost equal to minus the cell, so its leakage term
    D/h^2 (phi_c - ghost) becomes 2 D/h^2 phi_c on the diagonal."""
    h = (lx / nx, ly / ny, lz / nz)
    n = (nx, ny, nz)
    ncell = nx * ny * nz
    G = len(D)

    def cell(i, j, k):            # i fastest, like the solver
        return (k * ny + j) * nx + i

    M = sp.lil_matrix((G * ncell, G * ncell))
    F = sp.lil_matrix((G * ncell, G * ncell))
    for g in range(G):
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    r = g * ncell + cell(i, j, k)
                    diag = SIG_R[g]
                    for axis, (idx, size) in enumerate(((i, nx), (j, ny), (k, nz))):
                        c = D[g] / h[axis] ** 2
                        for step in (-1, 1):
                            nb = idx + step
                            if 0 <= nb < size:
                                pos = [i, j, k]
                                pos[axis] = nb
                                M[r, g * ncell + cell(*pos)] = -c
                                diag += c
                            else:
                                diag += 2 * c
                    M[r, r] = diag
                    for gf in range(G):
                        if SIG_S[gf][g]:
                            M[r, gf * ncell + cell(i, j, k)] = -SIG_S[gf][g]
                        F[r, gf * ncell + cell(i, j, k)] = CHI[g] * NUSIG_F[gf]
    return M.tocsc(), F.tocsc()


def scipy_k(M, F):
    lu = spla.splu(M)
    op = spla.LinearOperator(M.shape, matvec=lambda x: lu.solve(F @ x), dtype=float)
    vals = spla.eigs(op, k=1, which="LM", tol=1e-14, return_eigenvectors=False)
    k_sparse = vals[0]
    # Dense cross-check: the whole spectrum of M^-1 F, which is small here.
    dense = np.linalg.eigvals(np.linalg.solve(M.toarray(), F.toarray()))
    k_dense = dense[np.argmax(np.abs(dense))]
    return k_sparse, k_dense


def solver_k(exe, lx, ly, lz, nx, ny, nz):
    args = [exe, "--nx", str(nx), "--ny", str(ny), "--nz", str(nz),
            "--lx", str(lx), "--ly", str(ly), "--lz", str(lz),
            "--D", ",".join(map(repr, D)), "--sigr", ",".join(map(repr, SIG_R)),
            "--nusigf", ",".join(map(repr, NUSIG_F)), "--chi", ",".join(map(repr, CHI)),
            "--sigs", ",".join(repr(v) for row in SIG_S for v in row),
            "--tol-k", "1e-13", "--tol-src", "1e-11"]
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    fields = dict(f.split("=", 1) for f in out.split() if "=" in f)
    return float(fields["k_eff"]), int(fields["hit_cap"])


def main(exe):
    failures = 0
    # 4x4x4 as in BUILD.md, with unequal lengths so swapped axes would show,
    # and 3x4x5 so unequal counts per axis are covered too.
    for lx, ly, lz, nx, ny, nz in ((80, 100, 120, 4, 4, 4), (80, 100, 120, 3, 4, 5)):
        M, F = matrices(lx, ly, lz, nx, ny, nz)
        k_sparse, k_dense = scipy_k(M, F)
        k, cap = solver_k(exe, lx, ly, lz, nx, ny, nz)
        for name, ref in (("scipy eigs", k_sparse), ("numpy dense", k_dense)):
            imag = abs(ref.imag)
            rel = abs(k - ref.real) / abs(ref.real)
            ok = rel < TOL and imag < 1e-12 and not cap
            failures += not ok
            print(f"{'PASS' if ok else 'FAIL'} {name} vs solver, {lx}x{ly}x{lz} cm "
                  f"{nx}x{ny}x{nz}, {M.shape[0]} unknowns: solver={k:.15f} "
                  f"ref={ref.real:.15f} relerr={rel:.2e} tol={TOL:.0e}"
                  f"{' CAP HIT' if cap else ''}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
