"""Singh, Phys. Rev. B 105, 064406 (2022), Figs. 2 to 5.

Square lattice in which every atom is either a singlet (n = 0) or a spin one (n = 1), Eq. (2),
    H = Δ Σ_i n_i + J Σ_<ij> n_i n_j S_i·S_j,  J = 1.
Numerical linked cluster expansion through six bonds for the heat capacity, entropy,
uniform susceptibility and staggered structure factor per atom.
"""
import csv
import json
import glc

# States of an atom: the singlet, then Sᶻ = 1, 0, -1. All spin operators vanish on the singlet.
Sz = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, -1]]
Sp = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]  # S⁺/√2
Sm = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]  # S⁻/√2

# Evaluate at the temperatures T/J read from the figures.
temperatures = {}
with open("reference.csv") as f:
    for row in csv.DictReader(f):
        temperatures.setdefault(row["model"], set()).add(float(row["x"]))
        if row["observable"] != "Szz":
            # The curves of Figs. 3 to 5 fit other values of Δ than the printed ones.
            # compare.py tests this, so those values are needed at the same temperatures.
            other = {"2.3": "2.1", "2.4": "2.3", "2.5": "3.0", "3.0": "5.0"}[row["model"]]
            temperatures.setdefault(other, set()).add(float(row["x"]))

data = {}
for Delta, T in temperatures.items():
    T = sorted(T)
    d = float(Delta)
    model = glc.model(glc.unit_cell([1, 0], [0, 1]))
    atom = model.add_local([[0, 0, 0, 0], [0, d, 0, 0], [0, 0, d, 0], [0, 0, 0, d]],
                           {"z": Sz, "+": Sp, "-": Sm}, [0, 0], physical_spins=1)
    # S_i·S_j = Sᶻ_i Sᶻ_j + (S⁺_i S⁻_j + S⁻_i S⁺_j)/2
    for left, right in [("z", "z"), ("+", "-"), ("-", "+")]:
        model.add_product(glc.neighbours(model.cell), left, right)

    # Double precision keeps the largest clusters, with 4⁷ states, affordable.
    calc = glc.nlce(model, order=6, expansion=glc.bonds(), temperatures=T, arithmetic="double")
    calc.add_observable("Sz", glc.operator(atom, "z"))
    calc.add_covariances(momenta=[[1/2, 1/2]])  # (π, π)
    result = calc.run(threads=8)
    for n in [5, 6]:  # sums through five and six bonds
        data[f"{Delta}_{n}"] = {
            "T": T,
            "C": result.heat_capacity().at_order(n),
            "S": result.entropy().at_order(n),
            "chi": result.susceptibility("Sz").at_order(n),
            "Szz": result.variance("Sz", momentum=[1/2, 1/2]).at_order(n)}

with open("result.json", "w") as f:
    json.dump(data, f)
