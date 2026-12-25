"""Wentworth and Wang, J. Appl. Phys. 73, 5485 (1993), Fig. 1. Ising antiferromagnet, bcc lattice.

    H = |J| Σ_<ij> σ_i σ_j - (h + h_s) Σ_a σ_i - (h - h_s) Σ_b σ_j,  σ = ±1,               (1)
with nearest neighbours on opposite sublattices a and b. The paper expands the staggered
susceptibility at h_s = 0 in powers of K = β|J|, which it calls x. It keeps the effective field
y = β(h - 8|J|M) fixed, where M is the magnetization. Here βh is fixed, and compare.py changes to
fixed y.
"""
import json
import glc

cell = glc.unit_cell([2, 0, 0], [0, 2, 0], [0, 0, 2])
a = cell.add_site([0, 0, 0])
b = cell.add_site([1, 1, 1])

uniform = glc.components([glc.operator(a, "σ"), glc.operator(b, "σ")])
staggered = glc.components([glc.operator(a, "σ"), glc.operator(b, "σ", -1)])

# The field enters as the weights of σ = 1 and σ = -1. A single spin that is up in p of its
# states and down in q of them has <σ> = t = tanh(βh) = (p-q)/(p+q).
data = []
for p, q in [(1, 1), (3, 2), (2, 1), (3, 1), (4, 1)]:
    n = p + q
    sigma = [[(1 if i < p else -1)*int(i == j) for j in range(n)] for i in range(n)]
    spin = glc.local_space([[0]*n]*n, {"σ": sigma}, physical_spins=1)
    model = glc.model(cell, sites={a: spin, b: spin})
    model.add_product(glc.neighbours(cell), "σ", "σ", 1)

    # Order 4 gives M through K³ and the staggered susceptibility through K⁴. The paper goes to K⁸.
    calc = glc.high_temperature(model, order=4, symmetry=True)
    calc.add_observable({"M": uniform, "staggered": staggered})
    calc.add_covariances()
    result = calc.run(threads=8)
    # All terms of H commute with the staggered moment, so kTχ_s is its variance.
    data.append({"t": (p - q)/n, "M": list(result.expectation("M").coefficients),
                 "T chi": list(result.variance("staggered").coefficients)})

with open("result.json", "w") as f:
    json.dump(data, f)
