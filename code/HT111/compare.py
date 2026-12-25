"""Compare with Pokhilko and Zgid, J. Phys. Chem. Lett. 14, 5777 (2023), Supporting Information.

Pages S4–S13 print the coefficients of Eqs. (4) and (5), per spin, as polynomials in J1 and J2,
    χ = Σ_n c_n βⁿ,  c_n of degree n-1,   C = Σ_n d_n βⁿ,  d_n of degree n.
Each row of reference.csv is one term, for example fcc_S0.5_J1^2_J2^1.

With H = -J1 Σ S_i·S_j - J2 Σ S_i·S_j, Eq. (1), the first-order term of χ would be positive for
J1 > 0. The paper prints c_2 = -3/4 J1 - 3/8 J2 for spin 1/2. So its polynomials belong to the
opposite sign of both couplings, which is the one calculated here.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

runs = {(run["S"], run["J1"], run["J2"]): run for run in result}

def number(text, S):
    """The calculation for spin 1/2 is exact."""
    return Fraction(text) if S == 0.5 else float(Fraction(text))

def interpolate(points):
    """Coefficients of the polynomial through the points (x, y)."""
    total = [0]*len(points)
    for x, y in points:
        term = [y]
        for u, _ in points:
            if u != x:  # Multiply by (X - u)/(x - u).
                term = [(low - u*high)/(x - u) for low, high in zip([0] + term, term + [0])]
        total = [t + c for t, c in zip(total, term)]
    return total

for row in reference:
    _, S, power1, power2 = row["model"].split("_")
    S, i, j = float(S[1:]), int(power1[3:]), int(power2[3:])  # the term J1^i J2^j
    quantity, n = {"c": "chi", "d": "C"}[row["observable"]], int(row["power"])
    # The coefficient of βⁿ at each pair of couplings.
    values = {(J1, J2): number(run[quantity][n], S)
              for (s, J1, J2), run in runs.items() if s == S and n < len(run[quantity])}
    if j == 0:
        calculated = values[1, 0]
    elif i == 0:
        calculated = values[0, 1]
    else:
        # Divided by J1^(i+j), the coefficient is a polynomial in x = J2/J1. The run with J1 = 0
        # gives its highest term, which is taken out. The other runs give the rest.
        points = []
        for (J1, J2), value in values.items():
            if J1 != 0:
                x = Fraction(J2, J1)
                points.append((x, value/J1**(i+j) - values[0, 1]*x**(i+j)))
        calculated = interpolate(points)[j]

    residual = calculated - number(row["source"], S)
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
