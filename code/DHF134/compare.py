"""Compare with Verkholyak and Strečka, Phys. Rev. B 103, 184415 (2021), with J1 = 1.

Critical fields, Eqs. (6) and (9): lower and upper end of the 1/3 plateau, and saturation,
    lower       2J2²/(2 - J2)               = J2² + ...
    upper       1 + J2/2 - J2³/[2(2 - J2)]  = 1 + J2/2 + 0·J2² + ...
    saturation  1 + J2/2 + J2²/(2 - J2)     = 1 + J2/2 + J2²/2 + ...
They come from second-order perturbation theory about an Ising-Heisenberg diamond chain, which
contains part of J2 already. The paper says that they agree with the expansion about isolated
dimers and single spins through J2², so the comparison stops there.

Susceptibility per spin over g²μ_B² and specific heat per cell of three spins, to first
order in J2, Eqs. (13) and (14),
    χ = (β/3) [1/4 + 2/(3 + e^β) - β J2/(3 + e^β)],   C = 3β² e^(-β) / (1 + 3e^(-β))².
The reference file has their coefficients of J2⁰ and J2¹ at each β, which is the model name.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for name, run in result["gaps"].items():
    # Raising the field closes the gap at the upper end of the plateau. Lowering it closes
    # the gap at the other two fields.
    sign = 1 if name == "upper" else -1
    field = [sign*c for c in run["gap"]]
    field[0] += run["h"]
    series["trimer", name] = field

step = result["thermal"][3]["J2"]
for i, beta in enumerate(result["betas"]):
    for quantity in ("chi", "C"):
        low2, low1, middle, high1, high2 = [run[quantity][i] for run in result["thermal"]]
        # Five-point formula for the derivative with respect to J2.
        slope = (8*(high1 - low1) - (high2 - low2))/(12*step)
        series[str(beta), quantity] = [middle, slope]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
