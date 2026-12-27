"""Compare with Schamriß, Lenke, Mühlhauser and Schmidt, Phys. Rev. B 105, 184425 (2022).

`model` is the number of layers K and the limit. The power is that of I/J_s in the low limit,
in units of J_s, and that of J_s/I in the high limit, in units of I.
  energy         Tables IV and VI for K = 3 and 4, Eqs. (16) and (22) for K = 5 and 6. Per
                 vertex of the square lattice, which has N_c = 2 links in each layer.
  gap            Tables III and V, and Eqs. (19), (21) and (25). The lowest excitation at zero
                 momentum. The tables give the odd powers of the high gap for K = 4 as
                 multiples of √2, evaluated in reference.csv.
  double         Eq. (23), both pseudospins of a vertex reversed together, for K = 3
  off            Eq. (24), the lowest excitation at (π/2, 0)
  gamma1, off1   Eq. (18), branch k = 1 ... K-1 at momentum zero and at (π/2, 0), in the order
  ...            of increasing energy. The first-order matrix has the eigenvectors
                 v_β = √(2/K) sin(πkβ/K). reference.csv has -v·M₂·v for the part M₂ of the
                 matrix M that is multiplied by J_s²/I.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def lowest(branches):
    """The lowest branch for a small expansion parameter: the first different power decides."""
    return min(branches)

for row in reference:
    data, observable, n = result[row["model"]], row["observable"], int(row["power"])
    if observable == "energy":
        # Exact fractions as far as they go.
        exact = data.get("exact energy", [])
        calculated = Fraction(exact[n]) if n < len(exact) else data["energy"][n]
    elif observable == "gap" and "planes" in data:
        calculated = lowest([[Fraction(c) for c in plane] for plane in data["planes"]])[n]
    elif observable == "gap":
        calculated = lowest(data["gamma"])[n]
    elif observable == "off":
        calculated = lowest(data["off"])[n]
    elif observable == "double":
        # It moves only in second order. The two single reversals have the linear term -4.
        calculated = next(branch[n] for branch in data["gamma"] if abs(branch[1]) < 1e-9)
    else:
        point, k = observable[:-1], int(observable[-1])
        calculated = sorted(data[point])[k-1][n]
    tolerance = Fraction(row["tolerance"])
    if not tolerance and not isinstance(calculated, Fraction):
        raise ValueError("A zero tolerance requires an exact coefficient")
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
