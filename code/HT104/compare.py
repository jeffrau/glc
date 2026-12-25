"""Compare with Collins, Phys. Rev. B 2, 4552 (1970), Tables I–III.

Appendix C defines the coefficients through
    ξ_χ² = Σ_r v_r (J/kT)^r,   ξ_S² = Σ_r w_r (J/kT)^r
at k = 0 for a ferromagnet, and v'_r, w'_r in powers of |J|/kT at k = τ for an antiferromagnet.
The tables also list v' and w' for the fcc lattice. They are left out, because there is no τ
at which every neighbour has the opposite phase.

The twelve fourth-order values for fcc disagree, and Appendix B explains it. The formulas for x_4
and s_4 there contain [(z-1)² - p_1]/(z-1) Σ_2. A two-step walk that can go on to close a triangle
ends at a nearest neighbour, so this should be (z-1) Σ_2 - p_1 Σ_1. Then the appendix gives the
values calculated here. As printed, it gives eleven of the twelve values in Table III if the sum
of x²/2 over the walks in Σ_4 is 6016. Counting the walks gives 6012. Why the table has 6016 is
not known. The twelfth value, w_4 at S = 5/2, is 0.07 higher still.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

values = {}
for run in result:
    model = f"{run['lattice']}_{run['S']}"
    if run["k0"] == "0":
        values[model, "v"], values[model, "w"] = run["chi"], run["S(k)"]
    else:
        # The calculation has J > 0. Changing the sign of J changes the sign of the odd terms.
        values[model, "vp"] = [(-1)**r * c for r, c in enumerate(run["chi"])]
        values[model, "wp"] = [(-1)**r * c for r, c in enumerate(run["S(k)"])]

for row in reference:
    calculated = values[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
