"""Tang, arXiv:2608.03195 (2026), Section 2.

Classical Heisenberg ferromagnet on the square lattice, Eq. (2),
    H = -J Σ_<ij> S_i·S_j,  |S_i| = 1, each bond counted once.
The topological charge of a plaquette is the sum over two triangles, Eq. (9),
    ρ_ij = S_ij·(S_i+1,j × S_i+1,j+1) + S_ij·(S_i+1,j+1 × S_i,j+1).
This gives <ρρ'> through (βJ)⁴ for one plaquette and for neighbouring ones.

The product of the triple products of triangles abc and a'b'c' is a determinant,
    det [[a·a', a·b', a·c'], [b·a', b·b', b·c'], [c·a', c·b', c·c']],
so <ρρ'> is a sum of <D₁D₂D₃>, where each D is the dot product of two spins.
Such a product follows from the powers of one sum of dot products,
    D₁D₂D₃ = 1/(2² 3!) Σ_± (±₂)(±₃) (D₁ ±₂ D₂ ±₃ D₃)³,  D₁D₂ = 1/(2 2!) Σ_± (±)(D₁ ± D₂)².
"""
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb, factorial, prod
import glc
import glc.experimental as ex

# An open 5 × 5 square. The triangles lie among the inner 3 × 3 spins. Through (βJ)⁴ a path
# of bonds that leaves the square can only return to the spin it started from. By rotational
# invariance it then cancels against log Z.
cell = glc.unit_cell([5, 0], [0, 5])
sites = {(x, y): cell.add_site([x, y]) for x, y in product(range(5), repeat=2)}
model = glc.model(cell, spin=glc.classical_heisenberg())
links = {}
for p, q in combinations(sites, 2):
    nearest = abs(p[0]-q[0]) + abs(p[1]-q[1]) == 1
    if nearest or all(1 <= i <= 3 for i in p + q):
        # Links with J = 0 are there to measure S_p·S_q for spins that are not neighbours.
        links[p, q] = model.add_exchange(sites[p], sites[q], [0, 0], -1 if nearest else 0).bond

def triangles(x, y):
    """The two triangles of plaquette (x, y), Eq. (9)."""
    a, b, c, d = (x, y), (x+1, y), (x+1, y+1), (x, y+1)
    return [(a, b, c), (a, c, d)]

def moment(weights, k):
    """<Qᵏ> through (βJ)⁴ for Q = Σ weight·(S_p·S_q)."""
    Q = glc.bond_operator([links[pair] for pair in weights], tensors=list(weights.values()))
    # The derivative of order j of log Z with respect to a field on Q is βʲ times the
    # cumulant κⱼ of Q. The order counts these powers of β. GLC takes field_order ≥ 2.
    calc = ex.renormalized_high_temperature(model, order=4+k, field_order=max(k, 2),
                                            arithmetic="rational")
    calc.add_observable("Q", Q)
    result = calc.run(threads=2)
    kappa = {j: result.field_derivative("Q", j, per="cell").coefficients[j:] for j in range(1, k+1)}
    # Moments from cumulants, <Qᵐ> = Σ_j C(m-1, j-1) κⱼ <Qᵐ⁻ʲ>.
    Q_power = [[1, 0, 0, 0, 0]]
    for m in range(1, k+1):
        Q_power.append([sum(comb(m-1, j-1) * kappa[j][i] * Q_power[m-j][n-i]
                            for j in range(1, m+1) for i in range(n+1)) for n in range(5)])
    return Q_power[k]

# Pairs of plaquettes in Eq. (12).
plaquettes = {"local": [(1, 1), (1, 1)], "edge": [(1, 1), (2, 1)],
              "rising": [(1, 1), (2, 2)], "falling": [(1, 2), (2, 1)]}
data = {}
for name, (first, second) in plaquettes.items():
    data[name] = []
    for A, B in product(triangles(*first), triangles(*second)):
        total = [Fraction(0)]*5
        for order in permutations(range(3)):  # the six terms of the determinant
            parity = (-1)**sum(i > j for i, j in combinations(order, 2))
            # A spin times itself is one and drops out.
            dots = [tuple(sorted((p, B[i]))) for p, i in zip(A, order) if p != B[i]]
            k = len(dots)  # the number of factors D
            if k == 0:
                total[0] += parity
                continue
            for signs in product([1], *[[1, -1]]*(k-1)):
                weights = Counter()
                for pair, sign in zip(dots, signs):
                    weights[pair] += sign  # The same pair can occur twice.
                weights = {pair: w for pair, w in weights.items() if w}
                if weights:
                    factor = Fraction(parity*prod(signs), 2**(k-1)*factorial(k))
                    total = [t + factor*q for t, q in zip(total, moment(weights, k))]
        data[name].append([str(t) for t in total])

with open("result.json", "w") as f:
    json.dump(data, f)
