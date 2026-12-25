"""Pirnie, Wood and Eve, Mol. Phys. 11, 551 (1966). Heisenberg model with second neighbours.

    H = -2 J1 Σ_<ij> S_i·S_j - 2 J2 Σ_[kl] S_k·S_l,  spin 1/2,
with first and second neighbours on the simple cubic, bcc and fcc lattices. High-temperature
series for the uniform susceptibility, and on the bcc lattice for the staggered susceptibilities
of type I and II, through order six in J1/kT beyond the Curie law.
"""
import json
import glc

lattices = {
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}

def heisenberg(lattice, J1, J2, spin=0.5):
    cell = glc.unit_cell(*lattices[lattice])
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), -2*J1)
    if J2:
        model.add_exchange(glc.neighbours(cell, shell=2), -2*J2)
    return model

# The coefficients are polynomials in α = J2/J1 of degree six at most. Seven values fix them.
# The orders count two powers of β that belong to the field.
data = {}
for lattice in lattices:
    data[lattice + " uniform"] = []
    for J2 in range(-3, 4):
        calc = glc.high_temperature(heisenberg(lattice, 1, J2), order=8,
                                    algorithm="abstract_graphs", arithmetic="rational")
        calc.add_observable("2Sz", glc.spin([0, 0, 2]))
        chi = calc.run(threads=8).susceptibility("2Sz")
        data[lattice + " uniform"].append({"J1": 1, "J2": J2, "chi": chi.coefficients_text})

# Wave vectors of the two orders on the bcc lattice, in units of its reciprocal vectors.
# In type I the first neighbours of a site are opposite to it, and the second ones parallel.
# In type II the second neighbours are opposite. Half of the first neighbours are parallel.
orders = {"bcc I": [1/2, 1/2, 1/2], "bcc II": [1/4, 1/4, 1/4]}
data.update({name: [] for name in orders})
for J2 in range(-3, 4):
    # This series is in floating point. J1 = 3 gives small ratios α and an accurate fit.
    calc = glc.high_temperature(heisenberg("bcc", 3, J2), order=8, algorithm="abstract_graphs")
    calc.add_expectation("z", glc.spin("z"))
    calc.add_susceptibility("z", spatial=True)
    result = calc.run(threads=8)
    for name, q in orders.items():
        chi = result.susceptibility("z", momentum=q)
        data[name].append({"J1": 3, "J2": J2, "chi": chi.coefficients})

# One value disagrees, in the sixth order of type II. Other spins show which entry is wrong.
data["bcc II, other spins"] = []
for spin in (1, 1.5, 2.5):
    calc = glc.high_temperature(heisenberg("bcc", 1, 1, spin), order=8, algorithm="abstract_graphs")
    calc.add_expectation("z", glc.spin("z"))
    calc.add_susceptibility("z", spatial=True)
    chi = calc.run(threads=8).susceptibility("z", momentum=orders["bcc II"])
    data["bcc II, other spins"].append({"spin": spin, "chi": chi.coefficients})

with open("result.json", "w") as f:
    json.dump(data, f)
