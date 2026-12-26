"""Compare with Trebst, Monien, Hamer, Zheng and Singh, Phys. Rev. Lett. 85, 4373 (2000), Fig. 4.

The figure shows f E_b/J against δ at K = π/2 for two singlets, S1 and S2, and two triplets,
T1 and T2. The binding energy E_b is the distance to the bottom of the two-triplet
continuum. The series go to order 6 for singlets and 11 for triplets.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Multiplicity, position among the bound states of that multiplicity, and the factor f.
states = {"S1": (1, 0, 1), "S2": (1, 1, 10), "T1": (3, 0, 1), "T2": (3, 1, 25)}

for row in reference:
    multiplicity, position, scale = states[row["model"]]
    delta = float(row["x"])
    i = round(40*(1 - delta)/(1 + delta))  # λ = i/40
    calculated = 0.0  # no coupling between dimers at δ = 1, so these four points are controls
    if i > 0:
        point = result[row["power"]][i-1]
        energies = sorted(energy for m, energy in point["bound"] if m == multiplicity)
        # The factor 1 + δ goes from units of the strong bond to units of J.
        calculated = scale * (1 + delta) * (point["continuum"] - energies[position])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
