"""Compare with Sugimoto et al., Phys. Rev. B 87, 155143 (2013). Energies are in units of Jp.

  a1, a2, mixed   one triplet, ε(q) = 1 + α₁ cos q + α₂ cos 2q + 3/4 (α₁² + α₂²), Eq. (22). "cos n"
                  is the coefficient of cos nq. The harmonics missing from the equation are zero.
  bound           pair of triplets with spin 1 at q = π, 2 - α₁/2 + 9/8 α₁²
  delta2          its shift linear in α₂, which is α₂
  edge            start of the continuum of two triplets at q = π, 2 + 9/8 α₁²
  vacuum norm     3/16 α₁² per rung, the norm of the first-order ground state in Eq. (24)
  weight          α₁²/2, the norm of Sᶻ(π,0) on that state in Eq. (25)
The pair energies are on p. 5. Equation (7) defines the rung spin with a factor 1/2. Without
that factor the calculated weight would be the printed 1/2.

Equation (22) leaves out the second-order moves in which a pair of triplets is created and one of
them annihilates with the moving triplet. They give the harmonics that are missing. They also
lower the edge, which Eq. (22) alone would put at 2 + 3/2 α₁² and not at the printed 9/8.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

values = {}

# ε(q) = t_0 + 2 Σ_r t_r cos rq, with t_r the amplitude to move by r rungs.
harmonics = {name: np.array([[1], [2], [2], [2], [2]])*t for name, t in result["hopping"].items()}
harmonics["mixed"] = harmonics["a1=a2"] - harmonics["a1"] - harmonics["a2"]
for name in ("a1", "a2", "mixed"):
    for r in range(5):
        for power in (1, 2):
            values[name, f"cos{r}", power] = harmonics[name][r, power]

pair, minus, plus = result["pair"]
values["pi", "bound", 1], values["pi", "bound", 2] = pair["energy"][1:]
values["pi", "delta2", 1] = (plus["energy"][1] - minus["energy"][1])/(plus["alpha2"] - minus["alpha2"])

# Two free triplets with q = π have ε(k) + ε(π-k) = 2 + 2 α₁² (c_0 + c_2 cos 2k) for α₂ = 0.
c = harmonics["a1"][:, 2]
values["pi", "edge", 2] = 2*(c[0] - abs(c[2]))

# At first order the ground state gains pairs of triplets, each of energy 2. The norm of this
# part is minus the second-order energy divided by 2.
values["pi", "vacuum norm", 2] = -pair["ground state"][2]/2
# GLC gives the weight per spin. A rung has two.
values["pi", "weight", 2] = 2*pair["weight"][2]

for row in reference:
    calculated = values[row["model"], row["observable"], int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
