"""Compare with Brandt and Stolze, Z. Phys. B 64, 327 (1986), Tables 1-4.

Table 1 (spins at distance n in the infinite chain, "bulk n") and Table 2 (first spin of an
open chain, "end") print the integers m of
    M_2l(n) = Σ m Jxᵃ Jyᵇ Jzᶜ,  a + b + c = 2l.
Rotating every second spin by π about z changes the signs of Jx and Jy. About x it changes
the signs of Jy and Jz, and of σᶻ_n for odd n. So c is even, and a and b are odd for odd n
and even for even n.
The integers come from a fit to the couplings in result.json.

Table 3 (second and third spin of an open chain), Table 4a (bonds at distance n) and
Table 4b (first three bonds of an open chain) print M_2l for Jx = Jy = Jz = 1.

One value disagrees. In Table 1 the term Jx¹¹ Jy³ of M_14(1) is printed as 555,008, without a
minus sign. The term Jx³ Jy¹¹ has one, and the printed sum of the column needs it.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

J = np.array([run["J"] for run in result["xyz"]], dtype=float)

def coefficients(M, n, order):
    """The integers m for moments M at the couplings J."""
    powers = [(a, b, order-a-b) for a in range(n % 2, order+1, 2)
              for b in range(n % 2, order-a+1, 2)]
    terms = np.array([J[:, 0]**a * J[:, 1]**b * J[:, 2]**c for a, b, c in powers])
    # Divide by |J|^order to give strong and weak couplings the same weight.
    scale = np.linalg.norm(J, axis=1)**order
    m = np.linalg.lstsq((terms/scale).T, M/scale, rcond=None)[0]
    return {f"Jx{a} Jy{b} Jz{c}": int(np.rint(v)) for (a, b, c), v in zip(powers, m)}

calculated = {}
for order in range(2, 15, 2):
    for n in range(order//2 + 1):
        M = [run["bulk"][n][order] for run in result["xyz"]]
        calculated[f"bulk {n}", order] = coefficients(M, n, order)
for order in range(2, 19, 2):
    M = [run["end"][order] for run in result["xyz"]]
    calculated["end", order] = coefficients(M, 0, order)
for order in range(0, 17, 2):
    calculated["Table 3", order] = calculated["Table 4b", order] = {
        name: M[order] for name, M in result["open chain"].items()}
for order in range(0, 13, 2):
    calculated["Table 4a", order] = {
        f"r{n}": M[order] for n, M in enumerate(result["bulk energy"])}

for row in reference:
    value = calculated[row["model"], int(row["power"])][row["observable"]]
    residual = value - int(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
