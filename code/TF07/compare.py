"""Compare with Elliott, Pfeuty and Wood, Phys. Rev. Lett. 25, 443 (1970), Table I.

`model` is the dimension d. The observables are the critical field Γ_c/J(0) and the exponents
of Eq. (7),
    <Sᶻ> ~ (Γ_c - Γ)^β,   G ~ (Γ - Γ_c)^-t,   ω₀ ~ (Γ - Γ_c)^f,
with β written β* in the paper. `power` is the highest power of Γ/J(0) or J(0)/Γ used.

The authors used Padé approximants. They do not give the degrees, so no row is graded. Here
the logarithmic derivative of each series is fitted with all its terms. The smallest positive
pole gives the critical point and the residue gives the exponent. Γ_c is taken from ω₀. The
paper does not say which series it used. For G and ω₀, `actual` is from the approximant [1/2]
with numerator degree 1, and `other` is from [2/1]. The two show how much the result depends
on the choice. For <Sᶻ>, a series in Γ², `actual` is from [1/1].
"""
import csv
import json
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def critical(series, numerator, denominator):
    """Critical point and exponent."""
    fit = glc.Series(series).dlog_pade(numerator, denominator)
    pole = min(p.real for p in fit.poles if p.real > 0 and abs(p.imag) < 1e-9)
    return pole, glc.pade_residue(fit, pole).real

for row in reference:
    series = result[row["model"]]
    if row["observable"] == "beta":
        estimates = [critical(series["Sz"][::2], 1, 1)[1]]
    else:
        estimates = []
        for degrees in ((1, 2), (2, 1)):
            t = -critical(series["G"], *degrees)[1]
            pole, f = critical(series["gap"], *degrees)  # The pole is J(0)/Γ_c.
            estimates.append({"critical_field": 1/pole, "t": t, "f": f,
                              "t_plus_f": t + f}[row["observable"]])
    row.update(actual=estimates[0], residual=estimates[0] - float(row["source"]),
               status="ungraded", other=estimates[1] if len(estimates) > 1 else "")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print("None of the", len(reference), "values is graded.")
