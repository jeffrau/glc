"""Compare with Ixert and Schmidt, Phys. Rev. B 94, 195133 (2016), arXiv:1608.05618.

Energy and moment <Sᶻ> per spin, in units of J, against the edge field K/J (column "x"). The column
"power" is the order. Figures are numbered as in the arXiv version. The journal has Fig. 8 as
Fig. 13, 9 as 8, 10 as 9, 12 as 14, 13 as 11 and 14 as 12.
  f2, f4     spin-1/2 square lattice, energy and moment
  f6         the same with λ = 0.85, energy
  f8a, f8b   spin-1 square lattice, energy and moment
  f9, f10    spin-1/2 triangular lattice, energy and moment
  f12a, f12b spin-1 triangular lattice, energy and moment
  f13, f14   trimerized kagome lattice, energy against K/J at λ = 0.82 and against λ at K/J = 0.05

The kagome curves do not fit the field -K|s><s| of Eq. (10). They fit six times that field, which
the last line printed tests. The singlet of three spins 1 is a sum of six product states over √6,
so |s><s| without this normalization is six times larger. That is a guess at the reason.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

sixfold = []
for row in reference:
    source, tolerance = float(row["source"]), float(row["tolerance"])
    values = result[row["observable"]][row["x"]]
    if row["observable"] in ("f13", "f14"):  # Three spins per triangle.
        calculated = values["1"]/3
        sixfold.append(abs(values["6"]/3 - source) <= tolerance)
    else:
        calculated = values[row["power"]]

    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("With 6K,", sum(sixfold), "of", len(sixfold), "kagome points would agree")
