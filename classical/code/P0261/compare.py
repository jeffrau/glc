"""Compare with Oitmaa and Enting, J. Phys.: Condens. Matter 18, 10931 (2006), Appendices A to C.

Names in reference.csv:
    full, half    p = 1 and p = 1/2, where p = <S²> of a free B site, Eq. (4). The coefficients of Kⁿ
                  are the polynomials of Appendix A summed at this p,
        log       A_n of -βf per site, Eq. (2),
        chi       G_n of kTχ per site, Eq. (3), for the moment σ/2 on A and S on B,
    vac0 to vac4  the coefficients of y⁰ to y⁴ in the uⁿ terms of Appendix B,
        psi       ψ_n of -βf per pair of sites, Eq. (5),
        lossA     μ_n of 1 - <σ>, Eq. (6),
        lossB     μ_n of 1 - <S>, Eq. (7),
    ordered       Appendix C, for D = 0, which is y = 1,
        Z, A, B   the uⁿ terms of exp(Σ ψ_n uⁿ), <σ> and <S>.
The paper starts the sum in Eq. (7) at n = 4, but Appendix B also gives μ_2 = y for sublattice B.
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

# High temperature. At p = 1 all sites were equal, with moment ±1. Even powers of K join sites of the
# same sublattice, with moments (1/2)² and 1², on average 5/8. Odd powers join A to B, giving 1/2.
for n, c in enumerate(result["p=1"]["log Z"]):
    values["full", "log", n] = Fraction(c)
for n, c in enumerate(result["p=1"]["chi"]):
    values["full", "chi", n] = Fraction(c) * (Fraction(1, 2) if n % 2 else Fraction(5, 8))
# At p = 1/2 the results are per cell of one A and one B site.
for n, c in enumerate(result["p=1/2"]["log Z"]):
    values["half", "log", n] = Fraction(c)/2
for n, c in enumerate(result["p=1/2"]["chi"]):
    values["half", "chi", n] = Fraction(c)/2

# Low temperature. The uⁿ term is a polynomial in y. An S = 0 site has four bonds that cost √u each, so
# its power of y is n/2 or less. Z counts states, so the coefficients of 1 - <σ> and 1 - <S> are
# integers, and those of ψ are integers divided by n. This allows a fit one power of u at a time:
# fit, round the lowest power, subtract it and go on with the next.
u, y = np.array(result["low T"]["u"]), np.array(result["low T"]["y"])
last = 9  # the last power of u that is compared
from_integer = 0  # largest distance of a fitted coefficient from the nearest integer
bulk = {}  # bulk[observable, n] = coefficients of y⁰, y¹, ...
for name, f in [("psi", result["low T"]["log Z"]), ("lossA", result["low T"]["1 - sigma"]),
                ("lossB", result["low T"]["1 - S"])]:
    for n in range(1, last + 1):
        # The powers above u⁹ up to u²⁴ are fitted too, and dropped.
        powers = np.array([u**k * y**m for k in range(n, 25) for m in range(k//2 + 1)]).T
        scale = np.linalg.norm(powers, axis=0)  # brings all powers to the same size
        # The default rcond would drop some combinations of nearly equal powers.
        fit = np.linalg.lstsq(powers/scale, f, rcond=1e-16)[0] / scale
        divisor = n if name == "psi" else 1
        c = divisor * fit[:n//2 + 1]
        from_integer = max(from_integer, np.abs(c - np.rint(c)).max())
        bulk[name, n] = [Fraction(int(x), divisor) for x in np.rint(c)]
        f = f - sum(float(x) * u**n * y**m for m, x in enumerate(bulk[name, n]))
        for m, x in enumerate(bulk[name, n]):
            values[f"vac{m}", name, n] = x
print(f"fitted coefficients are within {from_integer:.2f} of an integer")

# D = 0 is y = 1, where the coefficients add up. Z = exp(ψ) follows from n Z_n = Σ_j j ψ_j Z_(n-j).
Z = [1]
for n in range(1, last + 1):
    Z.append(sum(j*sum(bulk["psi", j])*Z[n-j] for j in range(1, n + 1))/n)
    values["ordered", "Z", n] = Z[n]
    values["ordered", "A", n] = -sum(bulk["lossA", n])
    values["ordered", "B", n] = -sum(bulk["lossB", n])

for row in reference:
    calculated = values[row["model"], row["observable"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
