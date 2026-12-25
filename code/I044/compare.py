"""Compare with Parrinello, Scirè and Arai, Lett. Nuovo Cimento 6, 138 (1973), Tables II and III.

In powers of x = 1 - γ the paper writes
    E = E_0 [1 + C_1 x² + C_2 x⁴ + C_3 x⁶ + ...]   for the energy, where E_0 is that of the Néel state,
    ξ = 1 - [d_1 x² + d_2 x⁴ + d_3 x⁶ + ...]       for the staggered moment divided by the spin j.
Table II lists C_i and Table III lists d_i, to four decimals. "power" is the power of x.

The tables round the x² and x⁴ coefficients, but cut those of x⁶ off after four decimals. The
tolerance is therefore half a unit in the last place for x² and x⁴, and one unit for x⁶.

Three values disagree and look like misprints: C_2 of the spin-1/2 chain has the wrong sign, and
C_3 is wrong for the spin-1 chain and for spin 2 on the square lattice. The authors' next paper,
Phys. Rev. B 10, 265 (1974), Table I, has the calculated values.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    if row["observable"] == "C":
        energy = result[row["model"]]["energy"]
        calculated = energy[n] / energy[0]
    else:
        moment = result[row["model"]]["moment"]
        calculated = -moment[n] / moment[0]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
