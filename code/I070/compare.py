"""Compare with Gelfand, Phys. Rev. B 42, 8206 (1990).

Table I, columnar dimers. Coefficients of λⁿ in 4Ŝ(q) and 4M̂(q), Eqs. (2.7) and (2.8),
    Ŝ(q) = Σ_r <S_0·S_r> cos(q·r),  M̂(q) = Σ_r r² <S_0·S_r> cos(q·r).
In reference.csv the model "0.5,0" means J2 = 0.5 and q = (π, 0), and "0.5,0.5" means q = (π, π).

Table II, checkerboard dimers. Coefficients of λⁿ in
    χ₂ = -(1/N) ∂²E/∂μ²,  Eq. (4.3),
where μ multiplies the sum of S_i·S_j over horizontal dimers minus that over vertical dimers.
The model "chi,0.5" means J2 = 0.5. All printed coefficients are four times the calculated ones.
A field twice as large would do that, for example if each dimer were counted as (i,j) and as
(j,i), but the paper does not say so.

Fig. 5. Padé approximants [L/M] of 8E at λ = 1 against J2 (column x), with E the energy per spin
and L the degree of the numerator. C22 and C23 are [2/2] and [2/3] for columnar dimers, B22 is
[2/2] for checkerboard and R22 for striped dimers.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# <S·S> is three times <SᶻSᶻ>. GLC gives Σ_r <SᶻSᶻ> cos(q·r) and the correlation length
# ξ² = Σ_r r² <SᶻSᶻ> cos(q·r) / (4 Σ_r <SᶻSᶻ> cos(q·r)).
moments = {}
for model, run in result["correlations"].items():
    S = 3*np.array(run["S"])
    moments[model] = {"4S": 4*S, "4M": 4*np.convolve(4*S, run["xi^2"])}

for row in reference:
    name, n = row["observable"], int(row["power"])
    if row["x"]:
        energy = 8*np.array(result["energy"][f"{row['model']} {row['x']}"])
        L, M = int(name[1]), int(name[2])
        calculated = glc.Series(energy[:n+1]).pade(L, M).evaluate(1).real
    elif name == "chi2":
        calculated = result["response"][row["model"].removeprefix("chi,")][n]
    else:
        calculated = moments[row["model"]][name][n]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
four = [abs(4*row["actual"] - float(row["source"])) <= float(row["tolerance"])
        for row in reference if row["observable"] == "chi2"]
print("4 χ₂ agrees with", sum(four), "of", len(four), "printed values of χ₂")
