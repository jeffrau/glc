"""Compare with Oitmaa, Zheng and Tompsett, preprint cond-mat/0510769, Tables I and III.

bosons_* is filling 2/3 with coefficients of tⁿ. half is filling 1/2 with those of λⁿ.
  energy   E0 per site
  m        order parameter <n_α> - <n_γ>, or <n_α> - <n_β>
  pair     C_αβ - C_αγ, or C_αα - C_αβ, for nearest neighbours, C_ij = <n_i n_j>
  pair_bb  C_αα - C_ββ
  S        structure factor at k*, Eq. (10)

With n = Sᶻ + 1/2 each pair difference is that of <Sᶻ Sᶻ> plus m/2. By particle-hole
symmetry <Sᶻ Sᶻ> is the same on the two kinds of row, so C_αα - C_ββ = m.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for filling, data in result.items():
    m, contrast = np.array(data["m"]), np.array(data["contrast"])
    series[filling] = {"energy": np.array(data["energy"]), "m": m, "S": data["S"],
                       "pair": contrast + m[:len(contrast)]/2, "pair_bb": m}

# Σ_<ij> n_i n_j = Σ_<ij> Sᶻ_i Sᶻ_j + 3 Σ_i Sᶻ_i + 3/4 per site. At filling 2/3 the mean
# Sᶻ is 1/6, and GLC's energy includes -1.5 Sᶻ from the field.
series["two thirds"]["energy"][0] += 3/6 + 3/4 + 1.5/6
series["half"]["energy"][0] += 3/4
# At filling 1/2 the printed energy leaves out the field energy -h/2 (1 - λ) of the
# full and empty rows. Eq. (11) includes it. It vanishes at λ = 1.
series["half"]["energy"][:2] += [0.25/2, -0.25/2]

# Structure factor at filling 1/2: S = Σ_n a_n(field) λⁿ with the field h (1 - λ).
# The runs at h (1 + j/1024) give a_n at λ = -j/1024. Pass a polynomial in λ through them.
runs = {Fraction(-j, 1024): [Fraction(a) for a in values] for j, values in result["half"]["S"]}
runs[0].append(Fraction(result["half"]["S10"]))
S = [0]*11
for n in range(11):
    points = {x: a[n] for x, a in runs.items() if len(a) > n}
    for x, a in points.items():
        term = [a]  # becomes the coefficients of a Π (λ - y)/(x - y), over the other points y
        for y in points.keys() - {x}:
            term = [(low - y*high)/(x - y) for low, high in zip([0] + term, term + [0])]
        for k, c in enumerate(term[:11 - n]):
            S[n + k] += c
series["half"]["S"] = [float(c) for c in S]

for row in reference:
    filling = "half" if row["model"] == "half" else "two thirds"
    calculated = series[filling][row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
