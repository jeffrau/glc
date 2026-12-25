"""Oitmaa and Zheng, Phys. Rev. B 69, 064416 (2004), Table I.

Spin-1/2 antiferromagnet on the bcc lattice with first and second neighbours, Eq. (1),
    H = J1 Σ_<ij> S_i·S_j + J2 Σ_<<ij>> S_i·S_j.
Staggered susceptibility χ, Eqs. (6)-(8), for a field that couples to Σ_i η_i Sᶻ_i, in
powers of K = β J1. The coefficient of Kⁿ is a polynomial of degree n in α = J2/J1.

  AF1  η = +1 and -1 on the two simple cubic sublattices A and B.
  AF2  each of A and B is itself Néel ordered.
"""
import json
import glc

# AF1 has two sublattices, A and B. AF2 has four, in the order A1, B1, A2, B2.
af1 = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
for r in [0, 0, 0], [1/2, 1/2, 1/2]:
    af1.add_site(r)
af2 = glc.unit_cell([1, 1, 0], [1, -1, 0], [1, 0, 1])
for r in [0, 0, 0], [1/2, 1/2, 1/2], [1, 0, 0], [3/2, 1/2, 1/2]:
    af2.add_site(r)

# The paper goes to K^10 for AF1 and K^9 for AF2. Here the full polynomials go to K^6,
# from seven values of α: these six and α = 0. Two longer runs with one coupling only give
# the terms with α⁰ through K^8 and with αⁿKⁿ through the end of the table.
ratios = [1, -1, 0.5, -0.5, 0.875, -0.875]
data = {}
for phase, cell, eta, last in [("af1", af1, [1, -1], 10), ("af2", af2, [1, 1, -1, -1], 9)]:
    def T_chi(J1, J2, order):
        """Coefficients of Tχ per spin in powers of β, from β⁰."""
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), J1)
        model.add_exchange(glc.neighbours(cell, shell=2), J2)
        # The order counts two powers of β that belong to the field.
        # The default limit is 100,000 clusters. Order 12 needs the most.
        calc = glc.high_temperature(model, order=order + 2, symmetry=True,
                                    limits={"max_clusters": 16_000_000})
        calc.add_observable("staggered", glc.spin("z", weights=eta))
        return calc.run(threads=8).susceptibility("staggered").coefficients[1:]

    data[phase] = {"J1 only": T_chi(1, 0, 8), "J2 only": T_chi(0, 1, last),
                   "J1 = 1": {alpha: T_chi(1, alpha, 6) for alpha in ratios}}

with open("result.json", "w") as f:
    json.dump(data, f)
