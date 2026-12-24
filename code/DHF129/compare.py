from fractions import Fraction
import math
import numpy as np
from itertools import combinations
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "7d4219538cc0f77d0defbd87fecf04150ff16be53269f28c09dc69aad82ea1ab"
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

with open("result.json") as f:
    data = json.load(f)

def polynomial(h):
    energies = {tuple(p): np.array(e)+[h/2,0,0] for field,p,e in data if field==h}
    assert len(energies)==13
    axes = dict(zip("abcd", np.eye(4)))
    coeff = {("1",0): energies[tuple(axes["a"])][0]}
    for name, axis in axes.items():
        _, coeff[name,1], coeff[name*2,2] = energies[tuple(axis)]
    for x,y in combinations(axes,2):
        pair = energies[tuple(axes[x]+axes[y])]
        coeff[x+y,2] = pair[2]-coeff[x*2,2]-coeff[y*2,2]
    for p,e in energies.items():
        a,b,c,d = p
        if all(p):  # Three additional points on the ferrimagnetic branch.
            assert a+16*b-4*c-4*d < 0
        factors = dict(zip("1abcd",[1,*p]))
        predicted = np.zeros(3)
        for (term,degree),v in coeff.items():
            predicted[degree] += v*math.prod(factors[t] for t in term)
        np.testing.assert_allclose(predicted,e,rtol=0,atol=2e-13)
    return coeff

values = polynomial(.125)
other = polynomial(.25)
for key in values:
    assert abs(values[key]-other[key]) < 2e-13

for r in rows:
    v = float(values.pop((r["observable"],int(r["power"]))))
    if not math.isfinite(v):
        raise ValueError("Nonfinite coefficient")
    delta = v-float(Fraction(r["source"]))
    ok = abs(delta)<=float(r["tolerance"])
    r.update(actual=v, residual=delta, decision="inside" if ok else "outside")
assert not values
with open("comparison.csv","w",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
