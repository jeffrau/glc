"""Compare with Bullock, Phys. Rev. 137, A1877 (1965), Tables I-III.

Everything is divided by its value in the Néel state, where the energy is E0 and the
sublattice magnetization is S. For each lattice and spin the tables list
    I:   C₂, C₄ and E/E0 at β = 1, with E/E0 = 1 + C₂β² + C₄β⁴,  Eq. (11),
    II:  -η at β = 1, where η is the sum of Sᶻ_j Sᶻ_k over all bonds, η = -1 at β = 0,  Eq. (20),
    III: D₂, D₄ and ξ at β = 1, with the magnetization ξ = 1 - D₂β² - D₄β⁴,  Eq. (23).

Of the 32 values that disagree, 27 are totals that the paper added up from its rounded
coefficients. The others are D₄ in three cases, and ξ for spin 2 on the chain and spin 1/2 on
the bcc lattice. The paper's own formulas for C₄ and D₄, Eqs. (17), (19), (25) and (28), give
the coefficients calculated here. They exclude spin 1/2 on the chain, where all values agree.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    data, observable = result[row["model"]], row["observable"]
    S = float(row["model"].split("_")[1])
    energy = [c/data["energy"][0] for c in data["energy"]]
    moment = [c/S for c in data["moment"]]
    zz = [c/data["energy"][0] for c in data["zz"]]  # At β = 0 the energy is all from Sᶻ Sᶻ.

    calculated = {
        "C2": energy[2], "C4": energy[4], "energy": sum(energy),
        "minus_eta": sum(zz),
        "D2": -moment[2], "D4": -moment[4], "xi": sum(moment),
    }[observable]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
