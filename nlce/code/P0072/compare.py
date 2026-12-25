"""Compare with Schäfer, Placke, Benton and Moessner, Phys. Rev. Lett. 131, 096702 (2023).

Values in units of J. The column "power" is the number of plaquettes in the sum.
  ground        energy per spin at T = 0, column NLCE2 of Table I
  strong, weak  <S_i·S_j> on a strong and on a weak bond, rows NLCE1 and NLCE2 of Table S4
  thermal       energy per spin of the pyrochlore lattice at T/J = x, Fig. 2(a)
The models are P for pyrochlore, R for ruby and C for checkerboard, then the spin, 05 or 1.
A spin has one strong and two weak bonds, so the energy per spin is E = strong + 2 weak.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"]) - 1
    if row["observable"] == "thermal":
        calculated = result["thermal energy"][n][result["T"].index(float(row["x"]))]
    else:
        # The pyrochlore and ruby lattices have the same clusters of one and two hexagons.
        lattice, spin = row["model"][0], row["model"][1:]
        run = result[f"q={4 if lattice == 'C' else 6} S={'0.5' if spin == '05' else '1'}"]
        if row["observable"] == "ground":
            calculated = run["energy"][n]
        elif row["observable"] == "weak":
            calculated = run["weak"][n]/2
        else:
            calculated = run["energy"][n] - run["weak"][n]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
