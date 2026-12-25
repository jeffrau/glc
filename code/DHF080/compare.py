"""Compare with Gordon and Kee, Phys. Rev. Research 4, 013205 (2022), Eqs. (18) and (20).

In the lowest states of the dimers W = W_{j,0} acts as τˣ_j, Eq. (11), and Eq. (16) reads
    H_eff = -h Σ_j τˣ_j - J Σ_j τˣ_j τˣ_{j+1} - ...
The paper prints h (field) and J (pair, its J_{2,1}) in powers of g = K1/K0 with K0 = 1. Through
these orders the energy per dimer with all W = 1, all W = -1 and alternating W is
    E₊ = c - h - J,  E₋ = c + h - J,  E± = c + J.

GLC gives 5/576 for the g⁶ term of h at S = 1, where Eq. (18) has 133/6144. The printed number
is what Eq. (12) gives for three dimers alone. Eq. (12) lacks the subtracted terms of
perturbation theory, and four dimers also contribute at this order.

Open chains give the same 5/576. The part of the energy that is linear in the W of each dimer is
-h for every dimer, plus a constant from the two ends. The constant cancels between 3 and 4 dimers.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    energies = result[row["model"].removeprefix("spin")]
    plus, minus, alternating = [energies[W][int(row["power"])] for W in ("plus", "minus", "alternating")]
    if row["observable"] == "field":
        calculated = (minus - plus)/2
    else:
        calculated = (2*alternating - plus - minus)/4
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
def linear(chains):
    """Sum over the dimers j of the average of W_j E over all patterns of W."""
    return sum(sum(c["W"])*c["energy"] for c in chains) / len(chains)

h = linear(result["open"]["3"]) - linear(result["open"]["4"])
print(f"g⁶ term of h at S = 1 from open chains: {h:.12f}, 5/576 = {5/576:.12f}")
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
