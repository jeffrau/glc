import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "717dd38588af89d3408164038761acbea2db81acccf1be1da4cbf5d4a82c0d54"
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
from fractions import Fraction
import json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

for result in (data["2D"], data["3D"]):
    for j, step in enumerate((10000, 20000)):
        # Fourth-order one-sided difference of -E(h).
        readings = [result["E"]] + result["fields"][4*j:4*j+4]
        for n in range(5):
            moment = sum(w*Fraction(v[n]) for w, v in zip((25, -48, 36, -16, 3), readings))
            assert abs(moment*step/12 - Fraction(result["m"][n])) < Fraction(1, 10**9)


# At quadratic order only the flipped bond and its neighbours enter.
# Remove bulk and one-hole costs before extracting interactions.
def defect_terms(L):
    bulk = Fraction(data[f"bulk{L}"][2])*L**2
    def cost(name, holes):
        return (L**2-holes)*Fraction(data[f"{name}{L}"][2]) - bulk
    one = cost("single",1)
    vertical = cost("wall",L)/L
    terms = {"single":one, "wall":vertical, "zigzag":cost("zigzag",2*L)/(2*L)-vertical}
    for name in ("near","diagonal","axial"):
        terms[name] = cost(name,2)-2*one
    return terms

terms = defect_terms(6)
assert terms == defect_terms(8)
print("Static energies at second order", terms)
for row in rows:
    key,obs,n = row["model"],row["observable"],int(row["power"])
    if key=="vacancy":
        value = terms[obs]
    elif obs.endswith("sum"):
        # Table II measures energy in J/d.
        d = 3 if key=="3D" else 2
        value = sum(map(Fraction,data[key][obs[0]][:n+1]))*(d if obs[0]=="E" else 1)
    else:
        value = Fraction(data[key][obs][n])
    delta = value - Fraction(row["source"])
    ok = abs(delta)<=Fraction(row["tolerance"])
    row.update(actual=str(value), residual=str(delta), status="match" if ok else "mismatch")
with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
