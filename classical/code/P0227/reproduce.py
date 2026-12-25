"""Ohno, Okabe and Morita, Prog. Theor. Phys. 71, 714 (1984), Appendix 2(i).

Classical n-vector model on the simple cubic lattice far from its surface, Eq. (2.1),
    H = -J Σ_<ij> σ_i·σ_j,  |σ| = √n.
High-temperature series for the bulk susceptibility in K = J/kT, for n = 1 to 10.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])

data = {}
for n in range(1, 11):
    # With unit spins σ = √n s, the exchange is n J.
    model = glc.model(cell, spin=glc.classical_spin(n))
    model.add_exchange(glc.neighbours(cell), -n)

    # The order counts two powers of 1/T that belong to the field,
    # so 12 gives the susceptibility through K¹⁰.
    calc = ex.renormalized_high_temperature(model, order=12, arithmetic="rational")
    # One component of the spin. GLC writes spins with n = 1 or 2 as vectors in three
    # dimensions. The Ising spin, n = 1, points along z.
    component = [0, 0, 1] if n == 1 else [1] + [0]*(max(n, 3) - 1)
    calc.add_observable("s", glc.spin(component))
    # The threads share GLC's memory limit, and larger n needs more memory per thread.
    result = calc.run(threads=2 if n < 8 else 1)
    data[n] = [str(c) for c in result.susceptibility("s").coefficients[1:]]

with open("result.json", "w") as f:
    json.dump(data, f)
