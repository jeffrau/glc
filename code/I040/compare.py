"""Compare with Singh, Fleury, Lyons and Sulewski, Phys. Rev. Lett. 62, 2736 (1989).

Eq. (5) gives the B1g moments ρ_n = ∫ ωⁿ I(ω) dω / I_T, with I_T = ∫ I(ω) dω, as power
series in x. reproduce.py has the integrals, so each is divided by the series for I_T.
The one disagreement is the x² term of ρ₃. It is 103/6 = 17.1667, and the paper prints 17.16.

The A1g and B2g numbers on p. 2739 are printed at the end but not graded: the mean M₁ = ρ₁
and width M₂ = √(ρ₂ - ρ₁²) at x = 1, and the ratio of the total intensities. The paper
works to order x⁴ and does not say how it sums the series. These intensities start at x²,
so two further orders are left, and each number is a plain sum over them.
"""
import csv
import json
from fractions import Fraction
from math import sqrt

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def divide(a, b):
    """Power series a/b."""
    c = []
    for n in range(len(a)):
        c.append((a[n] - sum(c[j]*b[n-j] for j in range(n))) / b[0])
    return c

total = result["B1g"][0]
for row in reference:
    n = int(row["observable"].removeprefix("rho"))
    calculated = divide(result["B1g"][n], total)[int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# The paper's values for M₁, M₂ and the intensity ratio.
paper = {"A1g": "3.5 and 1.2", "B2g": "3.9 and 1.1"}
intensity = {}
for name in paper:
    # Terms x², x³ and x⁴, divided by x².
    I, first, second = [moment[2:] for moment in result[name]]
    rho1, rho2 = divide(first, I), divide(second, I)
    variance = [rho2[0] - rho1[0]**2, rho2[1] - 2*rho1[0]*rho1[1],
                rho2[2] - 2*rho1[0]*rho1[2] - rho1[1]**2]
    print(f"{name}: M1 = {sum(rho1):.3f}, M2 = {sqrt(sum(variance)):.3f}, paper {paper[name]}")
    intensity[name] = I
print(f"B2g/A1g intensity {sum(divide(intensity['B2g'], intensity['A1g'])):.3f}, paper 0.4")
