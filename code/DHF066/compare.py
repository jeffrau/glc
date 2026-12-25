"""Compare with Singh, Gelfand and Huse, Phys. Rev. Lett. 61, 2484 (1988), Table I.

The columns are coefficients of λⁿ for the two dimer arrangements A and B. With ε_ij = 1 on
the same sublattice and -1 otherwise, and N spins, Eq. (1) defines
  8E   eight times the ground-state energy per spin E0
  4S   four times S_π = (1/N) Σ_ij ε_ij <S_i·S_j>
  xi2  ξ² = Σ_ij ε_ij r_ij² <S_i·S_j> / Σ_ij ε_ij <S_i·S_j>
  chi  χ_π = -∂²E0/∂h², where h is a staggered field
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# GLC gives S(Q) of Sᶻ, a third of S_π. Its squared length is -S''(Q)/2S(Q) averaged over x
# and y. This is the mean of r²/4, as r² = x² + y², so ξ² is four times as large.
columns = {"8E": ("energy", 8), "4S": ("structure", 4*3), "xi2": ("length2", 4), "chi": ("chi", 1)}

for row in reference:
    name, factor = columns[row["observable"]]
    calculated = factor * result[row["model"]][name][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
