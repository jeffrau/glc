"""Compare with Schäfer et al., Z. Naturforsch. A 81, 471 (2026), arXiv:2511.21806.

  ground    Table III, left: energy per spin through n = 1, 2, 3 hexagons
  euler     Table III, right: the same sums S_m after Euler resummation,
                E_n = 2^-(n-1) Σ_{m=1..n} binomial(n-1, m-1) S_m
  triangle  Table IV: the same average for the sums S_m through m triangles
  nn        Fig. 12: <S_i·S_j> in the ground state on the bonds of each cluster, numbered by x
  other     the same for all other pairs of spins, from the authors' data (Zenodo 18222467)
The structure factor of Fig. 5(a-c) is also compared, on the authors' grid of momenta.
"""
import csv
import json
from itertools import accumulate
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def euler(S, n):
    if n == 1:
        return S[1]
    return glc.euler(increments=np.diff(S[1:n+1], prepend=0).tolist(), start=1)

hexagons = [0, *result["hexagons"]]  # S_0 is not used
triangles = list(accumulate(result["triangles"]))
# Table IV disagrees at every order. It agrees if S_1 is replaced by the energy of the eight
# triangles in a cell of six spins as if they shared no bonds, 8 (-3/4)/6 = -1.
uncorrected = [triangles[0], -1, *triangles[2:]]

for row in reference:
    n = int(row["power"])
    source, tolerance = float(row["source"]), float(row["tolerance"])
    row["alternate"] = ""
    if row["observable"] == "ground":
        calculated = hexagons[n]
    elif row["observable"] == "euler":
        calculated = euler(hexagons, n)
    elif row["observable"] == "triangle":
        calculated = euler(triangles, n)
        row["alternate"] = euler(uncorrected, n)
    else:
        calculated = result[row["observable"]][row["model"]][int(row["x"]) - 1]
    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
table = [row for row in reference if row["observable"] == "triangle"]
agree = [abs(row["alternate"] - float(row["source"])) <= float(row["tolerance"]) for row in table]
print("Table IV with S_1 = -1:", sum(agree), "of", len(table), "agree")

for panel in "abc":
    with open(f"map-fig5{panel}.json") as f:
        paper = json.load(f)["values"]
    difference = np.abs(np.array(result["maps"][f"fig5{panel}"]["values"]) - paper).max()
    print(f"Fig. 5({panel}): largest difference {difference:.1e}")
