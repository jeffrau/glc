"""Joseph and Farrell, Phys. Rev. B 14, 5121 (1976), Eqs. (1)-(8). Spin-one Ising model.

On the body-centred cubic lattice, with S = 0, ±1,
    -βH = K Σ_<ij> (S_i S_j + η S_i² S_j²) + Σ_i (h S_i + Λ S_i²).                      (1)
Up to a constant, Eq. (4) turns this into a coupling between equal states only,
    -βH = Σ_<ij> [a (P⁺_i P⁺_j + P⁻_i P⁻_j) + b P⁰_i P⁰_j] + Σ_i (h S_i + Λ' S_i²),
where P projects on S = 1, -1 or 0, a = 2K, b = K(η-1) and Λ' = Λ + 8K(η-1).
The paper expands the free energy in u = e^a - 1 and v = e^b - 1 at fixed h and Λ', through
total order 8.
"""
import json
import glc

cell = glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1])
site = cell.add_site([0, 0, 0])

# ln Z at fixed h and Λ'. The states S = 0, 1, -1 have weights 1, e^(Λ'+h) and e^(Λ'-h).
# Listing a state twice doubles its weight.
data = {}
for name, states, order in [("balanced", [0, 1, -1], 4), ("biased", [0, 1, 1, -1], 3)]:
    n = len(states)
    P = {str(S): [[int(i == j and states[i] == S) for j in range(n)] for i in range(n)]
         for S in (0, 1, -1)}
    spin = glc.local_space([[0]*n]*n, P, physical_spins=1)
    data[name] = {}
    # At fixed b/a, ln Z is a series in a. Five ratios separate its terms aⁱbʲ with i+j ≤ 4,
    # the highest total order calculated here.
    for ratio in (-2, -1, 0, 1, 2):
        model = glc.model(cell, sites={site: spin})
        model.add_product(glc.neighbours(cell), "0", "0", -ratio)
        model.add_product(glc.neighbours(cell), "1", "1", -1)
        model.add_product(glc.neighbours(cell), "-1", "-1", -1)
        calc = glc.high_temperature(model, order=order, symmetry=True)
        data[name][ratio] = calc.run().log_partition().coefficients

# The original model at η = h = Λ = 0, exactly, through K⁸.
model = glc.model(cell, spin=1)
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs", arithmetic="rational")
data["path"] = [str(c) for c in calc.run().log_partition().coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
