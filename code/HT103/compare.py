import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "2f08d1458dc7d5b0a13c73a8303fd9aaa99f31013892e363f596a3d1152d6fea"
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

"""Appendix, p. 663. Axial anisotropy in inverse susceptibility and specific heat."""
import json
from fractions import Fraction

import glc


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for spin in (0.5, 1, 1.5, 2):
    # B is the reciprocal of 3χ/[βS(S+1)] and C = −β² dE/dβ.
    samples = {}
    for d in (-2, -1, 0, 1, 2):
        energy, chi = data[f"{spin},{d}"]
        reduced = glc.Series([3*x/(spin*(spin+1)) for x in chi[1:]])
        inverse = reduced.reciprocal().coefficients
        for n in (1, 2, 3):
            samples["B", d, n] = inverse[n]
            samples["C", d, n] = -(n-1)*energy[n-1]

    # Extract the linear and quadratic D coefficients separately at each power of β.
    for observable in ("B", "C"):
        for n in range(1 if observable == "B" else 2, 4):
            z = [samples[observable, d, n] for d in (-2, -1, 0, 1, 2)]
            values[str(spin), observable+"1", n] = (8*(z[3]-z[1]) - (z[4]-z[0])) / 12
            if n == 2 or (observable == "C" and n == 3):
                values[str(spin), observable+"2", n] = (z[3]+z[1])/2 - z[2]

# Check the linear D term of B at third order against a spin-one dimer.
dimer = {}
for d in (-2, -1, 1, 2):
    chi = data[f"pair,{d}"]
    dimer[d] = glc.Series([1.5*x for x in chi[1:]]).reciprocal().coefficients[3]
pair = (8*(dimer[1]-dimer[-1]) - (dimer[2]-dimer[-2])) / 12
require(abs(pair-10/27) < 2e-13, "spin-one dimer")
require(abs(values["1", "B1", 3]-2*pair) < 2e-13, "coordination")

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
