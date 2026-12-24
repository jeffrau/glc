import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "ea1e83ae1c02b3f032f8223ad8f84405620df91eeae3fbd0462f93686182af84"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


def key(row):
    return (row['model'], row['observable'], int(row['power']))

"""Extract the three momenta and the coefficient D in Tables I and II."""
import csv
import json
import math
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)

values = {}
columns = ("ordering", "axis", "half", "D")
for lattice, block in data.items():
    # D for the dispersion is half the second derivative at zero in radians.
    for n in range(0, len(block["curvature"]), 2):
        for key, series in zip(columns, block["bands"]):
            values[lattice, "dispersion_"+key, n] = Fraction(series[n])
        values[lattice, "dispersion_D", n] = block["curvature"][n]/2

    # Connected zz has no elastic Bragg peak. Axial symmetry gives St = 2 Syy.
    for axis, name, factor in [("z", "longitudinal", 1), ("y", "transverse", 2)]:
        pairs = block[axis]["pairs"]
        special = block[axis]["values"]
        for n in range(2 if axis == "z" else 0, len(special[0]), 2 if axis == "z" else 1):
            for key, series in zip(columns, special[:3]):
                values[lattice, name+"_"+key, n] = factor*series[n]
            if axis == "z":
                assert abs(special[3][n]) < 2e-12
            # The physical expansion is about Γ for Sz and Q for Sy.
            # After the sublattice rotation both use the phase at Q.
            d = -factor/2 * math.fsum(r[0]**2*(-1)**sum(r)*row[n] for r, row in pairs)
            values[lattice, name+"_D", n] = d

    # For each pair ±r the q² coefficient of 2 a_r cos(r q) is −r² a_r.
    pole = block["pole"]
    assert len(pole) == 26
    for n in range(len(pole[0])):
        line = [row[n] for row in pole[:24]]
        harmonics = [math.fsum(v*math.cos(math.tau*i*r/24) for i, v in enumerate(line))/24 for r in range(13)]
        assert max(map(abs, harmonics[n+1:])) < 2e-12
        d = -math.fsum(r*r*harmonics[r] for r in range(1, n+1))
        for key, v in zip(columns, [line[0], pole[24][n], pole[25][n], d]):
            values[lattice, "weight_"+key, n] = v

with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len(values)
for row in rows:
    value = values.pop((row["model"], row["observable"], int(row["power"])))
    diff = Fraction(value) - Fraction(row["source"])
    row.update(actual=float(value), residual=float(diff),
               status="match" if abs(diff) <= Fraction(row["tolerance"]) else "mismatch")
with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
