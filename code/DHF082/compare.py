import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "a5ac69489c60016e259369786df0befc45563b5509527a2bd2a02d4309f0162b"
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


def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Isolate the fourth-order flux coefficient from two fixed-gauge traces."""
import json
import math
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

require(len(data) == 18, "both uniform flux sectors at nine exchange settings")
values, rows = {}, []
for z in [1, -1, 0.5]:
    quadratic = {}
    for y in [0.5, 1, 1.5]:
        energies = {}
        for sector, size in [("free", 1), ("full", 2)]:
            r = data[f"{z}_{y}_{sector}"]
            require(r["computed_order"] == 4 and len(r["excitation_flavors"]) == size, sector)
            diagonal = [h for h in r["hopping"] if h["a"] == h["b"] and h["delta"] == [0, 0, 0]]
            require(len(diagonal) == size, "one diagonal hopping per dimer")
            series = []
            for n in range(5):
                terms = [h["coefficients"][n] for h in diagonal]
                for x, imag in terms:
                    close(imag, 0, "real trace")
                # Per dimer, subtract the uniform field and halve the occupied trace.
                series.append((math.fsum(x for x, _ in terms)/size - (8 if n == 0 else 0))/2)
            for n in (1, 3):
                close(series[n], 0, "odd energy")
            energies[sector] = series
        f, u = energies["free"], energies["full"]
        for n in range(4):
            close(f[n], u[n], "flux first enters at fourth order")
        close(f[0], -abs(z), "isolated rung")
        quadratic[y] = abs(z)*f[2]
        coeff = (f[4]-u[4])*abs(z)**3/(2*y*y)
        rows.append(dict(Jz=z, Jy_over_Jx=y, constant=f[0], quadratic=f[2],
                         free4=f[4], full4=u[4], scaled_plaquette=coeff))
        if z == 1 and y == 1:
            values["dimer", "abs_Jz", 0] = f[0]
            values["dimer", "Jx2_Jy2_Q", 4] = coeff
    cy = (quadratic[1]-quadratic[0.5])/0.75
    cx = quadratic[1]-cy
    close(cx+2.25*cy, quadratic[1.5], "anisotropy holdout")
    if z == 1:
        values["dimer", "Jx2", 2] = cx
        values["dimer", "Jy2", 2] = cy
    else:
        close(cx, values["dimer", "Jx2", 2], "Jx scaling")
        close(cy, values["dimer", "Jy2", 2], "Jy scaling")
for row in rows:
    close(row["scaled_plaquette"], values["dimer", "Jx2_Jy2_Q", 4], "plaquette scaling")
write_csv("sectors.csv", rows)

references = read_csv("reference.csv")
assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
