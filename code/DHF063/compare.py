import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "1cd400f6693ceb3f057614b63e0f2e30eeb885f3f960d8675e2c456d9432883b"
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

import csv, json, math
from fractions import Fraction
def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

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

"""Compare exact compass coefficients with Eqs. (4) and (6)."""
import json
from fractions import Fraction



with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")


require(data["computed_order"] == 10 and data["arithmetic"] == "rational", "Exact compass series")
energy = list(map(Fraction, coefficients(data, "energy")))
vertical = list(map(Fraction, coefficients(data, "observable")))
require(vertical[:-1] == [n*energy[n] for n in range(1, 11)], "Energy derivative")
bands = data["bands"]
require([b["q_exact"] for b in bands] == [["0", "0", "0"], ["1/2", "0", "0"], ["0", "1/2", "0"]],
        "Missing momentum controls")
gap, flat, edge = [list(map(Fraction, b["series"]["coefficients"])) for b in bands]
require(gap == flat and len(gap) == 11, "Transverse momentum")
require(edge == [(-1)**n*x for n, x in enumerate(gap)], "Sign change at pi")

rows = []
for row in references:
    coeff = energy if row["observable"] == "energy" else gap
    actual = coeff[int(row["power"])]
    residual = actual - Fraction(row["source"])
    rows.append(dict(row, actual=actual, residual=residual, status="match" if not residual else "mismatch"))
write_csv("comparison.csv", rows)
