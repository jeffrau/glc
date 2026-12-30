"""Plischke and Zobin, Can. J. Phys. 55, 1125 (1977), Fig. 3. Ising model on the bcc lattice.

    H = J1 Σ_<ij> S_i S_j + J2 Σ_[ij] S_i S_j - μ Σ_i h_i S_i,  S = ±1,                    [1]
with J1 > 0 between nearest and J2 = -J1 between next-nearest neighbours. The field is h + h_st
on sublattice A and h - h_st on B. The paper expands the staggered susceptibility at h_st = 0
through (J1/kT)⁷ at fixed x = tanh(h/kT), with μ = 1.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([2, 0, 0], [0, 2, 0], [0, 0, 2])
A = cell.add_site([0, 0, 0])
B = cell.add_site([1, 1, 1])
data = {}

# x = 0. The order counts two powers of 1/T that belong to the field, so 8 gives kTχ_st
# through (J1/kT)⁶.
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), 1)
model.add_exchange(glc.neighbours(cell, shell=2), -1)
calc = ex.renormalized_high_temperature(model, order=8, arithmetic="rational")
calc.add_observable("staggered", glc.spin("z", weights=[1, -1]))
chi = calc.run(threads=8).susceptibility("staggered").coefficients
data["zero field"] = [str(c) for c in chi[1:]]

# x > 0, through (J1/kT)⁴. The field enters as the weights of S = 1 and S = -1. A single spin
# that is up in p of its states and down in q of them has <S> = x = (p-q)/(p+q).
staggered = glc.components([glc.operator(A, "S"), glc.operator(B, "S", -1)])
data["field"] = []
for p, q in [(3, 2), (2, 1), (3, 1), (4, 1)]:
    n = p + q
    S = [[(1 if i < p else -1)*int(i == j) for j in range(n)] for i in range(n)]
    spin = glc.local_space([[0]*n]*n, {"S": S}, physical_spins=1)
    model = glc.model(cell, sites={A: spin, B: spin})
    model.add_product(glc.neighbours(cell), "S", "S", 1)
    model.add_product(glc.neighbours(cell, shell=2), "S", "S", -1)
    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=4, symmetry=True,
                                limits={"max_clusters": 4_000_000})
    calc.add_observable("staggered", staggered)
    calc.add_covariances()
    # All terms of H commute with the staggered moment, so kTχ_st is its variance.
    result = calc.run(threads=8)
    data["field"].append([(p - q)/n, list(result.variance("staggered").coefficients)])

with open("result.json", "w") as f:
    json.dump(data, f)
