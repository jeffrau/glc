import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "3ff9a88370e7214b94802bc660f4b694d5a4b539dc7fd4141cf120725401b035"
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

import csv
import json
import math
from fractions import Fraction
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# A uniform 8 × 8 grid separates cosine harmonics through degree three.
q = [[i/8,j/8] for i in range(8) for j in range(8)]
spectra = glc.Result(data["i052_bands"]).band_branches(q)
bands = {"singlet": [], "triplet": []}
for point in spectra:
    assert sorted(b["multiplicity"] for b in point["branches"]) == [1,3]
    for b in point["branches"]:
        bands["singlet" if b["multiplicity"] == 1 else "triplet"].append(b["energy"])

for r in rows:
    key, n = r["observable"], int(r["power"])
    if key == "energy":
        value = data["i052_energy"]["series"]["energy_per_cell"]["coefficients"][n]
    elif key == "chi_d":
        series = data["i052_dimerization"]["series"]
        value = series["susceptibility_per_site"]["coefficients"][n]
        assert abs(4*value-series["susceptibility_per_cell"]["coefficients"][n]) < 1e-10
    else:
        kind, powers = key.split("_")
        i,j = map(int,powers)
        # Only the first symmetric harmonic carries a factor of 1/2 in print.
        factor = (2 if i else 1)*(2 if j else 1)*(2 if powers == "10" else 1)
        value = factor*math.fsum(e[n]*math.cos(math.tau*i*x)*math.cos(math.tau*j*y)
                                 for (x,y),e in zip(q,bands[kind]))/len(q)
    delta = value - float(Fraction(r["source"]))
    outcome = "match" if abs(delta) <= float(r["tolerance"]) else "mismatch"
    r.update(actual=value, residual=delta, status=outcome)

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
