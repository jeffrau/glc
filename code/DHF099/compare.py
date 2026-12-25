"""Compare with Uhrig and Normand, Phys. Rev. B 58, R14705 (1998), Eq. (1).

The paper prints t_ij, the amplitude for a triplet to hop by i dimers along the chain and j
chains across, through third order in λ, μ- and μ+. "t21 · λ^2 · u^1 · v^0" is the coefficient
of λ² μ- in t_21, with u = μ- and v = μ+. The power is the total degree.

Three values disagree, from two terms that look like misprints.
  t_20 has -λ²/16 in the paper and -λ²/32 in GLC. For μa = μb = 0 the model is the alternating
  chain, where the term in cos 2k is known to be -λ²/16 (Barnes et al., Phys. Rev. B 59, 11384).
  By Eq. (2) that term is 2 t_20.
  t_11 has λ μ-²/8 in the paper and λ μ-/8 in GLC. The paper has no term λ μ-, which is entered
  as zero, so this one shift gives two disagreements.
The printed first-order hops support GLC in both. At second order a hop in two steps is -1/2
times the product of the steps, as in the printed t_02 = -(μ-/2)²/2. That gives
t_20 = -(λ/4)²/2 = -λ²/32, and t_11 = λ μ-/8 from its two paths.
"""
import csv
import json
import re
import numpy as np

with open("result.json") as f:
    runs = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# At λ = 1 every amplitude is a polynomial Σ c_uv μ-^u μ+^v of total degree at most 3.
minus = np.array([run["minus"] for run in runs])
plus = np.array([run["plus"] for run in runs])
powers = [(u, v) for u in range(4) for v in range(4 - u)]
monomials = np.array([minus**u * plus**v for u, v in powers]).T

for row in reference:
    # The five digits in a name such as "t21 · λ^2 · u^1 · v^0"
    i, j, l, u, v = map(int, re.findall(r"\d", row["observable"]))
    n = l + u + v
    amplitude = [run["hopping"][f"{i} {j}"][n] for run in runs]
    c = np.linalg.lstsq(monomials, amplitude)[0]
    calculated = float(c[powers.index((u, v))])

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
