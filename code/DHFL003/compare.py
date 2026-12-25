"""Compare with the exponents at λ = 0 in Yamanaka, Hatsugai and Kohmoto, Phys. Rev. B 50, 559 (1994).

Sec. IV, p. 561, gives γ_± = 1.74(2) and γ_2 = 1.43(2) for the susceptibilities of the spin and the
polarization. They diverge as |β_c - β|^-γ, with β_c = -1 known exactly. The paper evaluates Padé
approximants at β_c and averages the three or four highest of [n-1/n], [n/n] and [n+1/n]. It does
not say which ones, or in which variable. Here the series are taken in z = β², and
    γ = (1 - z) d/dz ln(χ/z)  at z = 1,
from the [2/3] and [3/2] approximants, which use every coefficient. This choice is not the
paper's, so the estimates get no verdict.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def exponent_series(coefficients):
    """(1 - z) d/dz ln f for f = Σ_n coefficients[n] zⁿ."""
    slope = glc.Series(coefficients).logarithm().derivative().coefficients
    return np.convolve([1, -1], slope)[:len(slope)]

rows = []
for row in reference:
    # Only even powers of β occur, and χ starts at β².
    series = exponent_series(result[row["channel"]]["chi"][2::2])
    for L, M in [(2, 3), (3, 2)]:
        pade = glc.pade(series, L, M)
        # A pole on the way to the critical point would spoil the estimate. There is none.
        if any(0 < z.real <= 1 and abs(z.imag) < 1e-9 for z in pade.poles):
            raise ValueError("a pole between z = 0 and the critical point")
        gamma = pade.evaluate(1)
        rows.append({**row, "L": L, "M": M, "actual": gamma,
                     "residual": gamma - float(row["source"]), "status": "ungraded"})
        print(row["channel"], f"[{L}/{M}]", round(gamma, 4), "paper", row["source"])

    # The magnetization at λ = 0 is (1 - z)^b with b = 1/8 or 1/4. Every order must give this b.
    b = -exponent_series(result[row["channel"]]["moment"][::2])
    print(row["channel"], "magnetization exponent, order by order", b.cumsum().round(12))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
