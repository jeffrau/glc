"""Compare with Oitmaa, Phys. Rev. B 103, 214446 (2021), Fig. 2(a), at J× = 0.2.

The figure shows the ground-state energy per site in units of J: for AF1 a triangle at
J⊥ = 1.2 and for AF2 a circle at J⊥ = 0.4. "paper" is the centre of the marker and
"marker_scale" the distance from there to its top, both measured in the figure.

The paper sums the series at λ = 1 with Padé approximants to the energy and to its
logarithmic derivative, and plots a "subjective average" of them. It does not say which.
This lists those closest to the diagonal at order 10, and grades none:
  P46, P55, P64  [4/6], [5/5] and [6/4] approximants to E(λ)
  D45, D54       [4/5] and [5/4] approximants to E'(λ)/E(λ), with E(1) = E(0) exp ∫₀¹ (E'/E) dλ
An approximant with a real pole in 0 < λ ≤ 1 gives no energy. The pole is listed instead.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Gauss-Legendre points and weights for 0 < λ < 1.
x, w = np.polynomial.legendre.leggauss(80)
x, w = (x + 1)/2, w/2

table = []
for row in reference:
    paper = float(row["source"])
    series = glc.Series(result[row["phase"]])
    for method, L, M in [("P", 4, 6), ("P", 5, 5), ("P", 6, 4), ("D", 4, 5), ("D", 5, 4)]:
        fit = series.pade(L, M) if method == "P" else series.dlog_pade(L, M)
        poles = sorted(p.real for p in fit.poles if abs(p.imag) < 1e-9 and 0 < p.real <= 1)
        if poles:
            energy = None
        elif method == "P":
            energy = fit.evaluate(1)
        else:
            energy = series.coefficients[0]*np.exp(w @ [fit.evaluate(p) for p in x])
        table.append({
            "phase": row["phase"], "fit": f"{method}{L}{M}", "paper": paper,
            "marker_scale": row["marker_scale"], "energy": energy,
            "difference": None if poles else energy - paper,
            "blocking_pole": poles[0] if poles else None})

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, table[0])
    writer.writeheader()
    writer.writerows(table)
inside = sum(t["energy"] is not None and abs(t["difference"]) <= float(t["marker_scale"])
             for t in table)
print(inside, "of", len(table), "approximants fall within marker_scale of the paper,",
      sum(t["energy"] is None for t in table), "have a pole")
