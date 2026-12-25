"""Compare with Abdelshafy and Rigol, Phys. Rev. E 109, 054127 (2024), arXiv:2402.00931.

reference.csv  Fig. 4 (energy, Ising) and Fig. 5 (entropy, Heisenberg) with bonds ±1. The
               averages over the bonds are exact. The tolerance is the width of the drawing.
uniform.csv    Figs. 6-8, 10 and 11 with uniform bonds, energy (component 0), entropy (1) and
               heat capacity (2). Here both sides are averages over random bonds. The paper does
               not give the statistical errors of its curves, so these readings are not graded.
               The column calculation_se has the standard error of the calculated value.
All quantities are per site.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
with open("uniform.csv") as f:
    uniform = list(csv.DictReader(f))

for row in reference:
    if row["observable"] == "ising":
        t = result["Fig. 4"]["T"].index(float(row["x"]))
        calculated = result["Fig. 4"]["E"][row["model"] + row["power"]][t]
    else:
        t = result["Fig. 5"]["T"].index(float(row["x"]))
        calculated = result["Fig. 5"]["S - ln 2"][t] + np.log(2)
    residual = calculated - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=calculated, residual=residual, status=status)
print(sum(row["status"] == "match" for row in reference), "of", len(reference),
      "agree in Figs. 4 and 5")

def average(row, order):
    """Average over the 16 repetitions and its standard error, for the quantity in this row."""
    run, component = result[row["model"]], int(row["component"])
    t = run["T"].index(float(row["temperature"]))
    values = [repetition[component][t] for repetition in run[order]]
    return (np.mean(values) + (np.log(2) if component == 1 else 0),
            np.std(values, ddof=1)/np.sqrt(len(values)))

for row in uniform:
    order = "Heisenberg Sq3" if row["series"] == "Q3" else row["series"]
    calculated, standard_error = average(row, order)
    row.update(actual=calculated, residual=calculated - float(row["source"]), status="ungraded",
               calculation_se=standard_error)

# In Fig. 7 the curves labelled with three squares do not fit that order. They fit four squares.
three = [row for row in uniform if row["observable"].startswith("f7") and row["series"] == "Sq3"]
for order in ["Sq3", "Sq4"]:
    inside = sum(abs(average(row, order)[0] - float(row["source"])) <= float(row["resolution"])
                 for row in three)
    print(f"Fig. 7, label three squares, against {order}: {inside} of {len(three)}",
          "within the width of the drawn line")

rows = reference + uniform
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, list(dict.fromkeys(key for row in rows for key in row)))
    writer.writeheader()
    writer.writerows(rows)

# Tables III and IV: number of bond choices for each cluster in Fig. 6, by its number of
# building blocks, on the left (ε = 0.005) and on the right (ε = 0.0001).
R = {n: (1e5, 6e7) for n in (3, 4, 5, 6)}
R |= {7: (1e5, 5.5e7), 8: (1e5, 4e7), 9: (1e5, 2.8e7), 10: (1e5, 2e7), 12: (1e4, 1e7),
      13: (3e3, 5.5e6), 14: (2.5e3, 4e6), 15: (2e3, 1.7e6)}
choices = {
    "L": {1: (3e4, 1e8), 2: (2e4, 8e7), 3: (7.5e3, 5.5e7), 4: (7.5e3, 2.8e7), 5: (7e3, 1.8e7),
          6: (4e3, 5.5e6)},
    "Sq": {1: (1.5e4, 1.2e8), 2: (7.5e3, 1e8), 3: (3.75e3, 4e7), 4: (3e3, 5.5e6),
           5: (2.5e3, 1.7e6)},
    "S": {2: (5e4, 3e7), 3: (4e4, 3e7), 4: (3e4, 2.4e7), 5: (2e4, 1.8e7), 6: (1e4, 1.5e7),
          7: (4.5e3, 8e6)},
    "R": R}
# Each cluster, named for example L-5-9 with 5 blocks, enters a sum with some multiplicity per
# site and has its own random bonds. The variances add up with the squares of these factors.
with open("graphs.json") as f:
    multiplicity = json.load(f)["multiplicity"]
print("Standard error of the energy at T = 1 expected in Fig. 6, left and right:")
for order, factors in multiplicity.items():
    variance = 0
    for cluster, factor in factors.items():
        family, size, _ = cluster.split("-")
        variance += factor**2 * result["variance"][cluster]/np.array(choices[family][int(size)])
    left, right = np.sqrt(variance)
    print(f"  {order:4} {left:.3g} {right:.3g}")
