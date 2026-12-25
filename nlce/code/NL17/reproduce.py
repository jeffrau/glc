"""Haldar et al., Phys. Rev. X 11, 031062 (2021), Fig. 9(a).

Ising chain with frustrating second neighbours (ANNNI), Eq. (1) with Pauli matrices,
    H = -Σ_i σˣ_i σˣ_{i+1} + κ Σ_i σˣ_i σˣ_{i+2} - Γ Σ_i σᶻ_i,  Γ = 0.2.
Energy per site at fixed temperature as a function of κ, from the numerical linked cluster
expansion of Appendix A in maximally connected clusters: open chains of up to 15 consecutive
sites with all bonds between them.
"""
import csv
import json
import glc

Gamma = 0.2
temperatures = [0.2, 0.1, 0.05]

# The values of κ at the points of the three curves, read from the figure to 0.001.
with open("reference.csv") as f:
    kappas = sorted({float(row["x"]) for row in csv.DictReader(f)})

data = {"T": temperatures, "kappa": kappas, "energy": []}
for kappa in kappas:
    # With S = σ/2 a coupling J between Pauli matrices is 4J between spins, and the field is 2Γ.
    model = glc.model(field=[0, 0, 2*Gamma])
    a = model.add_spin(0.5)
    model.add_exchange(a, a, [1], [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
    model.add_exchange(a, a, [2], [[4*kappa, 0, 0], [0, 0, 0], [0, 0, 0]])
    # Double precision is enough, and much faster for the largest chains.
    calc = glc.nlce(model, expansion=glc.rectangles(), order=15, temperatures=temperatures,
                    arithmetic="double")
    result = calc.run(threads=8)
    data["energy"].append(result.energy.values)  # summed through 1, 2, ..., 15 sites

with open("result.json", "w") as f:
    json.dump(data, f)
