"""Compare with Malinoski, Phys. Rev. B 8, 1170 (1973), Appendix B, linear chain.

With a = S(S+1)/3, u = cos K, v = cos 2K and I₀(1) = 1, the paper prints
    <ω⁰>_zz/(βa) = 1 + βa [4(u + vH) + (4/5) D (1 - 1/4a)],
    <ω²>_zz/(16βa²) = (1-u) G² + (1-v) L² + βa {-(4/5) D (1 - 1/4a) [(1-u) G² + (1-v) L²]
        + 2 G² L (3 - 2u - v)} - (β/2) [(1-u) G² + (1-v) L² H],
    <ω⁰>_xx/(βa) = 1 + βa [4(uG + vL) - (2/5) D (1 - 1/4a)],
    <ω²>_xx/(16βa²) = (3/20) D² (1 - 1/4a) - uG - vLH + (1 + H² + G² + L²)/2
        + βa {-2uG(H + L) - v(L + G²H) + 3(H + G²L)}
        + β {(uG³ + vL³)/4 - (G² + HL²)/2 + (uG + vH²L)/4}
        + βa D (1 - 1/4a) [-(2/5)(uG + vLH) + (7/5)(1 + H²) - G² - L²]
        + (3/70) βa D³ [1 - 3/(2a) + 5/(16a²)].
reference.csv holds the coefficient of β² in <ω⁰>/a and those of β and β² in <ω²>/(16a²).
A model name gives S, G, H, L, D, i for K = iπ/2, and the spin axis.

<ω⁰> is the susceptibility at wavevector K. <ω²> is the thermal average <[S, [H, S]]> of
Eq. (2.3), which is 2 <S [H, S]>, twice the first frequency moment.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    S = float(row["model"].split(",")[0])
    a = S*(S + 1)/3
    n = int(row["power"])
    series = result[row["model"]]
    if row["observable"] == "M0":
        calculated = series["chi"][n]/a
    else:
        calculated = 2*series["M1"][n]/(16*a**2)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
