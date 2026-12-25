"""Compare with Mila and Schmidt, arXiv:1005.2495v1 (2010), Eq. (1.20).

The effective model for the bosons b_i on the rungs of the ladder is
    H = - Σ_i Σ_{j=1,2} t_j (b†_i b_{i+j} + h.c.) - t1' Σ_i (b†_{i-1} b_{i+1} + h.c.) n_i
        - μ Σ_i n_i + Σ_i Σ_{j=1,2} v_j n_i n_{i+j}.
The paper prints its parameters to second order in x = J∥/J⊥, with J⊥ = 1,
    t1 = x/2,  t2 = x²/4,  t1' = -x²/4,  v1 = x/2 - 3x²/8,  v2 = 0,  μ = B - 1 + 3x²/4.
In the reference file t1' is called correlated, and the constant term of μ is B - 1 for B = 0.65.

Three printed terms are wrong. They should be t2 = x²/8, t1' = -x²/8 and -3x²/4 in μ. The operators
T±2 come with x/2 and change the energy by 2, so the second-order term is (x²/8) [T2 T-2 - T-2 T2],
where the paper has x²/4. A boson blocks the vacuum fluctuations on two links, each worth -3x²/8,
which raises its energy by 3x²/4 and lowers μ.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

hopping, interaction = result["hopping"], result["interaction"]
calculated = {
    # Changing the sign of b_i on every second rung changes the sign of t1, and of no other
    # parameter. With this choice t1 is positive, as in the paper.
    "t1": hopping["1"],
    "t2": [-c for c in hopping["2"]],
    "correlated": [-c for c in interaction["correlated"]],
    "v1": interaction["V1"],
    "v2": interaction["V2"],
    "mu": [-c for c in hopping["0"]],
}

for row in reference:
    x = calculated[row["observable"]][int(row["power"])]
    residual = x - float(Fraction(row["source"]))
    row.update(actual=x, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
