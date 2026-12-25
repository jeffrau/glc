"""Compare with White, Sundar and Hazzard, arXiv:1710.07696 (2017), Figs. 2-4.

The column "power" is the number of sites n in the largest clusters. "transform" is
  identity       <σˣ> summed through n sites, Figs. 2(a,b), 3 and 4(a,b)
  abs_increment  Δ_n = |<σˣ>_n - <σˣ>_{n-1}|, Fig. 4(c,d)
  connected      <σˣ_i σˣ_j> - <σˣ_i><σˣ_j> for nearest neighbours, Fig. 2(c)

Three curves do not follow from the paper's own equations.
  Fig. 3     Six commuting bonds give cos⁶(2Jt) for Eq. (4). The figure shows cos⁶(Jt).
  Fig. 4(a)  The figure shows <σˣ> < 0. The spins start in the lowest state of the Ising term,
             so that conservation of energy gives h<σˣ> >= 0. All points fit with the sign reversed.
  Fig. 4(c,d)  The points at 0.15 fit at t = 0.2. Those at 0.45 agree.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["model"]]
    at = run["t"].index(float(row["time"]))
    n = int(row["power"]) - 1  # The lists start at one site.
    if row["transform"] == "connected":
        calculated = run["correlation"][n][at] - run["product"][n][at]
    elif row["transform"] == "abs_increment":
        calculated = abs(run["sigma_x"][n][at] - run["sigma_x"][n - 1][at])
    else:
        calculated = run["sigma_x"][n][at]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
