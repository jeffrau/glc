"""Compare with Marland, J. Phys. A 14, 2047 (1981), Tables 1, 5 and 7.

Coefficients of xⁿ, with x = λ², at h = 0+. Per site, M = <σᶻ> on the chain and M = <σᶻ>/2 on
the square and triangular lattices, where the field in H is h/2.
  M           the magnetization
  chi         the susceptibility χ = ∂M/∂h, divided by x
  -dchi/dh    its first derivative -∂χ/∂h, divided by x
  d2chi/dh2   its second derivative ∂²χ/∂h², divided by x
  C           the "specific heat" -∂²E₀/∂(1/λ)², divided by λ⁴, with E₀ the energy at h = 0
The tables leave out these leading powers.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for lattice, data in result.items():
    moment = np.array(data["Sz"])          # one row for each field, one column for each power of λ
    if lattice == "chain":
        moment = 2*moment                  # σᶻ = 2Sᶻ
    zero_field = moment[data["h"].index(0)]
    # At each power of λ, M(h) = M₀ + M₁h + M₂h² + ... from the polynomial through all fields.
    # It is fitted in units of the step, where the field takes the values -6 to 6.
    step = data["h"][-1]/6
    fit = np.polynomial.polynomial.polyfit(np.array(data["h"])/step, moment, 12)
    M1, M2, M3 = fit[1]/step, fit[2]/step**2, fit[3]/step**3
    # A term e λᵐ of E₀ is e y^-m with y = 1/λ, and -∂²/∂y² gives -m(m+1) e λ^(m+2).
    m = np.arange(moment.shape[1])
    C = -m*(m + 1)*data["energy"]
    # Row n of the tables has λ^(2n) for M and λ^(2n+2) in M₁, M₂, M₃ and E₀.
    series["tf_" + lattice] = {"M": zero_field[::2], "chi": M1[2::2], "-dchi/dh": -2*M2[2::2],
                               "d2chi/dh2": 6*M3[2::2], "C": C[2::2]}

for row in reference:
    calculated = series[row["model"]][row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
