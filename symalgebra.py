"""
SymAlgebra-Py: Complete Symbolic Computation Toolkit for Non-Associative Algebras.

Features:
  1. General finite-dimensional non-associative algebras via structure constants.
  2. Standard n-dimensional Filiform Lie algebras (L_n) and graded variants.
  3. Finite-dimensional Zinbiel (dual Leibniz) algebras.
  4. Exact symbolic solvers for:
       - Derivations: Der(A)
       - Anti-derivations: ADer(A)
       - 1/2-derivations (delta-derivations)
       - Transposed Poisson structures (commutative associative product compatible with Lie bracket)
       - 2-local derivation verification on basis pairs
  5. Identity verifiers: Anti-commutativity, Jacobi identity, Zinbiel identity, Associativity.

Dependencies:
  pip install sympy
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import sympy as sp


class NonAssociativeAlgebra:
    """
    Represents an n-dimensional algebra over a field of characteristic 0,
    defined by structure constants:
        e_i * e_j = sum_{k=1}^n c_{ij}^k e_k   (1-based basis indexing).
    """

    def __init__(
        self,
        dim: int,
        structure_constants: Optional[Dict[Tuple[int, int], Dict[int, sp.Expr | int]]] = None,
    ) -> None:
        if dim < 1:
            raise ValueError("Algebra dimension must be at least 1.")
        self.dim: int = dim
        self.constants: Dict[Tuple[int, int], Dict[int, sp.Expr]] = {}
        if structure_constants:
            for (i, j), terms in structure_constants.items():
                self.set_product(i, j, terms)

    def set_product(self, i: int, j: int, terms: Dict[int, sp.Expr | int]) -> None:
        """Sets e_i * e_j = sum_k coeff * e_k using 1-based basis indices."""
        if not (1 <= i <= self.dim and 1 <= j <= self.dim):
            raise IndexError(f"Basis indices ({i}, {j}) out of range 1..{self.dim}.")
        cleaned = {k: sp.sympify(v) for k, v in terms.items() if sp.sympify(v) != 0}
        for k in cleaned:
            if not (1 <= k <= self.dim):
                raise IndexError(f"Target basis index {k} out of range 1..{self.dim}.")
        if cleaned:
            self.constants[(i, j)] = cleaned
        elif (i, j) in self.constants:
            del self.constants[(i, j)]

    def product(self, i: int, j: int) -> Dict[int, sp.Expr]:
        """Returns sparse dictionary {k: c_{ij}^k} for e_i * e_j."""
        return self.constants.get((i, j), {})

    def multiply_vectors(self, u: sp.Matrix, v: sp.Matrix) -> sp.Matrix:
        """Computes the algebra product u * v for column vectors u, v in K^n."""
        n = self.dim
        res = sp.zeros(n, 1)
        for i in range(1, n + 1):
            ui = u[i - 1, 0]
            if ui == 0:
                continue
            for j in range(1, n + 1):
                vj = v[j - 1, 0]
                if vj == 0:
                    continue
                for k, c_ijk in self.product(i, j).items():
                    res[k - 1, 0] += ui * vj * c_ijk
        return res

    def structure_tensors(self) -> List[sp.Matrix]:
        """Returns list of n matrices C^{(k)} where (C^{(k)})_{i,j} = c_{i+1, j+1}^{k+1}."""
        tensors: List[sp.Matrix] = []
        for k in range(1, self.dim + 1):
            mat = sp.zeros(self.dim, self.dim)
            for (i, j), terms in self.constants.items():
                if k in terms:
                    mat[i - 1, j - 1] = terms[k]
            tensors.append(mat)
        return tensors

    def solve_delta_derivations(self, delta: sp.Expr | int | float = 1) -> Tuple[int, List[sp.Matrix]]:
        """
        Solves the generalized derivation equation:
            D(e_i * e_j) = delta * (D(e_i) * e_j + e_i * D(e_j))   [when delta != -1]
        Special modes:
          - delta = 1    : Standard Derivations Der(A): D(xy) = D(x)y + xD(y)
          - delta = -1   : Anti-derivations ADer(A):     D(xy) = D(x)y - xD(y)
          - delta = 1/2  : 1/2-derivations:              D(xy) = 1/2 (D(x)y + xD(y))
        Returns (dimension, list_of_basis_matrices).
        """
        n = self.dim
        delta_sym = sp.sympify(delta)
        vars_mat = sp.Matrix(n, n, lambda r, c: sp.Symbol(f"d_{r+1}_{c+1}"))
        equations: List[sp.Expr] = []

        for i in range(1, n + 1):
            for j in range(1, n + 1):
                # LHS: D(e_i * e_j) = sum_m c_{ij}^m D(e_m)
                lhs = sp.zeros(n, 1)
                for m, c_ij_m in self.product(i, j).items():
                    lhs += c_ij_m * vars_mat[:, m - 1]

                # Term 1: D(e_i) * e_j = sum_r d_{r, i} (e_r * e_j)
                term1 = sp.zeros(n, 1)
                for r in range(1, n + 1):
                    d_ri = vars_mat[r - 1, i - 1]
                    if d_ri != 0:
                        for k, c_rj_k in self.product(r, j).items():
                            term1[k - 1, 0] += d_ri * c_rj_k

                # Term 2: e_i * D(e_j) = sum_r d_{r, j} (e_i * e_r)
                term2 = sp.zeros(n, 1)
                for r in range(1, n + 1):
                    d_rj = vars_mat[r - 1, j - 1]
                    if d_rj != 0:
                        for k, c_ir_k in self.product(i, r).items():
                            term2[k - 1, 0] += d_rj * c_ir_k

                if delta_sym == -1:
                    rhs = term1 - term2
                else:
                    rhs = delta_sym * (term1 + term2)

                diff = lhs - rhs
                for k in range(n):
                    expr = sp.simplify(diff[k, 0])
                    if expr != 0:
                        equations.append(expr)

        unknowns = list(vars_mat)
        if not equations:
            basis = []
            for idx in range(len(unknowns)):
                m = sp.zeros(n, n)
                m[idx // n, idx % n] = 1
                basis.append(m)
            return len(basis), basis

        linear_sys, _ = sp.linear_eq_to_matrix(equations, unknowns)
        nullspace = linear_sys.nullspace()
        basis_matrices = [sp.Matrix(n, n, list(vec)) for vec in nullspace]
        return len(basis_matrices), basis_matrices

    def derivations(self) -> Tuple[int, List[sp.Matrix]]:
        """Computes dimension and basis matrices of Der(A)."""
        return self.solve_delta_derivations(delta=1)

    def anti_derivations(self) -> Tuple[int, List[sp.Matrix]]:
        """Computes dimension and basis matrices of ADer(A)."""
        return self.solve_delta_derivations(delta=-1)

    def half_derivations(self) -> Tuple[int, List[sp.Matrix]]:
        """Computes dimension and basis matrices of 1/2-derivations."""
        return self.solve_delta_derivations(delta=sp.Rational(1, 2))

    def is_2_local_derivation(self, matrix_op: sp.Matrix) -> bool:
        """
        Checks whether a given n x n linear operator matrix_op acts as a 2-local derivation
        on all pairs of basis elements (e_i, e_j), i.e., for each (i, j) there exists
        D_{i,j} in Der(A) such that matrix_op(e_i) = D_{i,j}(e_i) and matrix_op(e_j) = D_{i,j}(e_j).
        """
        n = self.dim
        if matrix_op.shape != (n, n):
            raise ValueError(f"Operator matrix must be {n}x{n}.")
        der_dim, der_basis = self.derivations()
        if der_dim == 0:
            return matrix_op == sp.zeros(n, n)

        alphas = sp.symbols(f"alpha_0:{der_dim}")
        generic_der = sp.zeros(n, n)
        for a, mat in zip(alphas, der_basis):
            generic_der += a * mat

        for i in range(n):
            for j in range(i, n):
                eqs = list(generic_der[:, i] - matrix_op[:, i]) + list(
                    generic_der[:, j] - matrix_op[:, j]
                )
                sol = sp.linsolve(eqs, alphas)
                if not sol:
                    return False
        return True

    def verify_associativity(self) -> bool:
        """Verifies (e_i * e_j) * e_k == e_i * (e_j * e_k) for all basis triples."""
        n = self.dim
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                for k in range(1, n + 1):
                    lhs: Dict[int, sp.Expr] = {}
                    for m, c1 in self.product(i, j).items():
                        for t, c2 in self.product(m, k).items():
                            lhs[t] = lhs.get(t, sp.Integer(0)) + c1 * c2

                    rhs: Dict[int, sp.Expr] = {}
                    for m, c1 in self.product(j, k).items():
                        for t, c2 in self.product(i, m).items():
                            rhs[t] = rhs.get(t, sp.Integer(0)) + c1 * c2

                    keys = set(lhs.keys()) | set(rhs.keys())
                    if any(sp.simplify(lhs.get(t, 0) - rhs.get(t, 0)) != 0 for t in keys):
                        return False
        return True

    def readable_products(self, bracket_notation: bool = False) -> Dict[str, str]:
        """Formats non-zero multiplication table entries into human-readable strings."""
        out: Dict[str, str] = {}
        for (i, j), terms in sorted(self.constants.items()):
            if bracket_notation and i >= j:
                continue
            key = f"[e_{i}, e_{j}]" if bracket_notation else f"e_{i} * e_{j}"
            parts: List[str] = []
            for k, coeff in sorted(terms.items()):
                if coeff == 1:
                    parts.append(f"e_{k}")
                elif coeff == -1:
                    parts.append(f"-e_{k}")
                else:
                    parts.append(f"{coeff}*e_{k}")
            out[key] = " + ".join(parts).replace("+ -", "- ")
        return out


class LieAlgebra(NonAssociativeAlgebra):
    """Finite-dimensional Lie algebra with bracket [x, y]."""

    def set_bracket(self, i: int, j: int, terms: Dict[int, sp.Expr | int]) -> None:
        """Sets [e_i, e_j] = sum_k c_k e_k and automatically enforces [e_j, e_i] = -[e_i, e_j]."""
        if i == j:
            if any(sp.sympify(v) != 0 for v in terms.values()):
                raise ValueError("Skew-symmetry requires [e_i, e_i] = 0.")
            return
        self.set_product(i, j, terms)
        neg_terms = {k: -sp.sympify(v) for k, v in terms.items()}
        self.set_product(j, i, neg_terms)

    def verify_jacobi(self) -> bool:
        """Verifies anti-commutativity and the Jacobi identity across all basis triples."""
        n = self.dim
        for i in range(1, n + 1):
            if self.product(i, i):
                return False
            for j in range(1, n + 1):
                p_ij = self.product(i, j)
                p_ji = self.product(j, i)
                all_keys = set(p_ij.keys()) | set(p_ji.keys())
                if any(sp.simplify(p_ij.get(k, 0) + p_ji.get(k, 0)) != 0 for k in all_keys):
                    return False
                for k in range(1, n + 1):
                    acc: Dict[int, sp.Expr] = {}
                    for a, b, c in [(i, j, k), (j, k, i), (k, i, j)]:
                        for m, c1 in self.product(a, b).items():
                            for t, c2 in self.product(m, c).items():
                                acc[t] = acc.get(t, sp.Integer(0)) + c1 * c2
                    if any(sp.simplify(v) != 0 for v in acc.values()):
                        return False
        return True

    def transposed_poisson_structures(self) -> Tuple[int, List[List[sp.Matrix]]]:
        """
        Finds all commutative associative products (*) on the Lie algebra L making (L, *, [,])
        a Transposed Poisson algebra, satisfying the transposed Leibniz rule:
            2 * z * [x, y] = [z * x, y] + [x, z * y].
        Returns (dimension_of_TP_space, basis_structure_tensors).
        """
        n = self.dim
        # Symmetric structure constants mu_{ij}^k = mu_{ji}^k for 1 <= i <= j <= n
        mu_vars: Dict[Tuple[int, int, int], sp.Symbol] = {}
        unknowns: List[sp.Symbol] = []
        for i in range(1, n + 1):
            for j in range(i, n + 1):
                for k in range(1, n + 1):
                    sym = sp.Symbol(f"mu_{i}_{j}_{k}")
                    mu_vars[(i, j, k)] = sym
                    mu_vars[(j, i, k)] = sym
                    unknowns.append(sym)

        equations: List[sp.Expr] = []

        # Transposed Leibniz identity: 2 * (e_z * [e_x, e_y]) = [e_z * e_x, e_y] + [e_x, e_z * e_y]
        for z in range(1, n + 1):
            for x in range(1, n + 1):
                for y in range(x + 1, n + 1):
                    # LHS: 2 * sum_m c_{xy}^m (e_z * e_m)
                    lhs = sp.zeros(n, 1)
                    for m, c_xy_m in self.product(x, y).items():
                        for k in range(1, n + 1):
                            lhs[k - 1, 0] += 2 * c_xy_m * mu_vars[(z, m, k)]

                    # RHS1: [e_z * e_x, e_y] = sum_m mu_{zx}^m [e_m, e_y]
                    rhs1 = sp.zeros(n, 1)
                    for m in range(1, n + 1):
                        mu_zx_m = mu_vars[(z, x, m)]
                        for k, c_my_k in self.product(m, y).items():
                            rhs1[k - 1, 0] += mu_zx_m * c_my_k

                    # RHS2: [e_x, e_z * e_y] = sum_m mu_{zy}^m [e_x, e_m]
                    rhs2 = sp.zeros(n, 1)
                    for m in range(1, n + 1):
                        mu_zy_m = mu_vars[(z, y, m)]
                        for k, c_xm_k in self.product(x, m).items():
                            rhs2[k - 1, 0] += mu_zy_m * c_xm_k

                    diff = lhs - (rhs1 + rhs2)
                    for k in range(n):
                        expr = sp.simplify(diff[k, 0])
                        if expr != 0:
                            equations.append(expr)

        linear_sys, _ = sp.linear_eq_to_matrix(equations, unknowns)
        nullspace = linear_sys.nullspace()

        basis_products: List[List[sp.Matrix]] = []
        for vec in nullspace:
            sub_map = dict(zip(unknowns, vec))
            mats = []
            for k in range(1, n + 1):
                mk = sp.zeros(n, n)
                for i in range(1, n + 1):
                    for j in range(1, n + 1):
                        mk[i - 1, j - 1] = sub_map[mu_vars[(i, j, k)]]
                mats.append(mk)
            basis_products.append(mats)

        return len(basis_products), basis_products


class FiliformLieAlgebra(LieAlgebra):
    """
    Standard n-dimensional filiform Lie algebra L_n (n >= 3) with non-zero brackets:
        [e_1, e_i] = e_{i+1},  [e_i, e_1] = -e_{i+1}   for 2 <= i <= n - 1.
    """

    def __init__(self, dim: int) -> None:
        if dim < 3:
            raise ValueError("Standard filiform Lie algebra requires dim >= 3.")
        super().__init__(dim)
        for i in range(2, dim):
            self.set_bracket(1, i, {i + 1: 1})


class ZinbielAlgebra(NonAssociativeAlgebra):
    """
    Finite-dimensional Zinbiel (dual Leibniz) algebra satisfying:
        (x * y) * z = x * (y * z) + x * (z * y).
    """

    def verify_zinbiel_identity(self) -> bool:
        """Verifies (e_i * e_j) * e_k == e_i * (e_j * e_k) + e_i * (e_k * e_j)."""
        n = self.dim
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                for k in range(1, n + 1):
                    lhs: Dict[int, sp.Expr] = {}
                    for m, c1 in self.product(i, j).items():
                        for t, c2 in self.product(m, k).items():
                            lhs[t] = lhs.get(t, sp.Integer(0)) + c1 * c2

                    rhs: Dict[int, sp.Expr] = {}
                    for m, c1 in self.product(j, k).items():
                        for t, c2 in self.product(i, m).items():
                            rhs[t] = rhs.get(t, sp.Integer(0)) + c1 * c2
                    for m, c1 in self.product(k, j).items():
                        for t, c2 in self.product(i, m).items():
                            rhs[t] = rhs.get(t, sp.Integer(0)) + c1 * c2

                    keys = set(lhs.keys()) | set(rhs.keys())
                    if any(sp.simplify(lhs.get(t, 0) - rhs.get(t, 0)) != 0 for t in keys):
                        return False
        return True


def run_demo() -> None:
    """Runs a complete demonstration across Filiform Lie and Zinbiel algebras."""
    print("=" * 64)
    print("SymAlgebra-Py: Symbolic Verification Report")
    print("=" * 64)

    # 1. Filiform Lie Algebra L_5
    L5 = FiliformLieAlgebra(dim=5)
    print("\n[1] Standard 5-Dimensional Filiform Lie Algebra (L_5)")
    print("    Non-zero brackets:", L5.readable_products(bracket_notation=True))
    print("    Jacobi identity verified:", L5.verify_jacobi())

    der_dim, der_basis = L5.derivations()
    ader_dim, _ = L5.anti_derivations()
    hder_dim, _ = L5.half_derivations()
    tp_dim, _ = L5.transposed_poisson_structures()

    print(f"    dim Der(L_5)   = {der_dim}  (Expected: {2*5 - 1})")
    print(f"    dim ADer(L_5)  = {ader_dim}")
    print(f"    dim 1/2-Der    = {hder_dim}")
    print(f"    dim TP(L_5)    = {tp_dim}")
    print("    First basis matrix of Der(L_5):")
    sp.pprint(der_basis[0])

    # Verify that a linear combination of derivations is a 2-local derivation
    sample_op = 2 * der_basis[0] - der_basis[1]
    print("    Is sample operator a 2-local derivation?:", L5.is_2_local_derivation(sample_op))

    # 2. 3-Dimensional Null-Filiform Zinbiel Algebra
    Z3 = ZinbielAlgebra(dim=3)
    Z3.set_product(1, 1, {2: 1})
    Z3.set_product(1, 2, {3: 1})
    Z3.set_product(2, 1, {3: 1})

    print("\n[2] 3-Dimensional Null-Filiform Zinbiel Algebra (Z_3)")
    print("    Multiplication table:", Z3.readable_products())
    print("    Zinbiel identity verified:", Z3.verify_zinbiel_identity())
    z_der_dim, _ = Z3.derivations()
    z_ader_dim, _ = Z3.anti_derivations()
    print(f"    dim Der(Z_3)   = {z_der_dim}")
    print(f"    dim ADer(Z_3)  = {z_ader_dim}")
    print("=" * 64)


if __name__ == "__main__":
    run_demo()
